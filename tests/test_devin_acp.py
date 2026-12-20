"""Exercise real subprocess pipes with a deterministic ACP peer."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from mira.config import LLMConfig, load_config
from mira.core.passes import agentic_review_loop
from mira.exceptions import LLMError
from mira.llm import create_llm
from mira.llm.devin_acp import DevinACPProvider
from mira.llm.response_parser import parse_llm_response

PEER = r"""
import sys, os, json, time
def read():
    return json.loads(sys.stdin.readline())
def send(**kw):
    print(json.dumps(dict(jsonrpc="2.0",**kw)),flush=True)
def reply(method,**result):
    m=read()
    assert m["method"] == method
    send(id=m["id"], result=result)
assert "GITHUB_TOKEN" not in os.environ and "MIRA_DEVIN_CREDENTIALS" not in os.environ
reply("initialize",protocolVersion=1)
m=read()
assert m["method"]=="session/new" and m["params"]["mcpServers"]==[]
sid=m["params"]["cwd"]
assert os.path.samefile(sid,os.getcwd())
send(id=m["id"],result={"sessionId":sid})
m=read()
assert m["method"]=="session/prompt" and m["params"]["sessionId"]==sid
mode=sys.argv[1]
if mode=="eof": sys.exit(4)
if mode=="bad": print("not json",flush=True);sys.exit()
if mode=="error": send(id=m["id"],error={"message":"sensitive"});sys.exit()
if mode=="hang":
    print("ready",file=sys.stderr)
    time.sleep(60)
send(id=3,method="session/request_permission",params={"sessionId":sid})
assert read()["result"]["outcome"]["outcome"]=="cancelled"
send(id="fs",method="fs/read_text_file",params={})
assert read()["error"]["code"]==-32601
def chunk(kind,s):
    send(method="session/update",params={"sessionId":sid if mode!="foreign" else "other",
         "update":{"sessionUpdate":kind,"content":{"type":"text","text":s}}})
chunk("agent_thought_chunk","hidden")
if mode in ("verbose","oversize"):
    kind = "agent_thought_chunk" if mode=="verbose" else "agent_message_chunk"
    for _ in range(17): chunk(kind,"x"*262144)
if mode=="tool": chunk("tool_call","")
value=json.dumps({"comments":[],"summary":sid})
value={"invalid":"{","schema":"{}","plain":"hello"}.get(mode,value)
for part in (value[:4],value[4:]):
    chunk("agent_message_chunk",part)
send(id=m["id"],result={"stopReason":"cancelled" if mode=="stop" else "end_turn"})
"""


@pytest.fixture
def peer(monkeypatch):
    spawn = asyncio.create_subprocess_exec
    processes = []
    monkeypatch.setenv("GITHUB_TOKEN", "sensitive")
    monkeypatch.delenv("MIRA_DEVIN_CREDENTIALS", raising=False)

    async def launch(command, *args, **kw):
        assert args == (
            "acp",
            "--agent-type",
            "summarizer",
            "--process-model",
            "in-process",
            "--model=test",
        )
        proc = await spawn(sys.executable, "-c", PEER, command, **kw)
        processes.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    return processes


def provider(mode="ok", timeout=8):
    llm = create_llm(
        LLMConfig(
            provider="devin-acp", model="test", devin_command=mode, devin_timeout_seconds=timeout
        )
    )
    assert isinstance(llm, DevinACPProvider)
    return llm


@pytest.mark.asyncio
async def test_review_loop_and_isolation(peer):
    llm = provider()
    results = await asyncio.gather(
        *(
            agentic_review_loop(llm, [{"role": "user", "content": "diff"}], object())
            for _ in range(2)
        )
    )
    assert all(not r.error and not r.tool_calls for r in results)
    paths = {parse_llm_response(r.raw_arguments).summary for r in results}
    assert len(paths) == 2 and all(not Path(p).exists() for p in paths)
    assert llm.usage["total_tokens"] > 0
    assert len(peer) == 2
    assert await provider("plain").complete([], json_mode=False) == "hello"


@pytest.mark.asyncio
async def test_stream_and_retained_answer_have_separate_limits(peer, monkeypatch):
    assert "hidden" not in await provider("verbose").review([])
    with pytest.raises(LLMError, match="response too large"):
        await provider("oversize").review([])
    monkeypatch.setattr("mira.llm.devin_acp._WIRE_LIMIT", 1024 * 1024)
    with pytest.raises(LLMError, match="stream too large"):
        await provider("verbose").review([])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["eof", "bad", "error", "foreign", "stop", "tool", "invalid", "schema"]
)
async def test_fail_closed(peer, mode):
    with pytest.raises(LLMError) as exc:
        await provider(mode).review([])
    assert "sensitive" not in str(exc.value)
    assert peer[0].returncode is not None


@pytest.mark.asyncio
async def test_timeout_and_cancel(peer, caplog):
    with pytest.raises(LLMError, match="timeout"):
        await provider("hang", 1).complete([])
    assert "phase=session/prompt limit_seconds=1 deadline_expired=True" in caplog.text
    previous = len(peer)
    task = asyncio.create_task(provider("hang", 30).complete([]))
    async with asyncio.timeout(20):
        while len(peer) == previous:
            await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(p.returncode is not None for p in peer)


def test_repo_cannot_change_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "mira.config._global_defaults", {"llm": {"provider": "devin-acp", "model": "trusted"}}
    )
    path = tmp_path / ".mira.yaml"
    path.write_text(
        "llm: {provider: openai, devin_command: bad, devin_socket: bad, model: bad, indexing_model: bad}"
    )
    cfg = load_config(path, use_dashboard=False).llm
    assert cfg.provider == "devin-acp" and cfg.model == "trusted"
    assert cfg.devin_command == "devin" and cfg.devin_socket is None and cfg.indexing_model is None


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets")
@pytest.mark.asyncio
async def test_worker_model_and_cancel(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    reader = asyncio.StreamReader()
    writer = Mock()
    writer.drain = AsyncMock()
    for seq, result in enumerate([{"protocolVersion": 1}, {"sessionId": "one"}, {}], 1):
        reader.feed_data(
            json.dumps({"jsonrpc": "2.0", "id": seq, "result": result}).encode() + b"\n"
        )
    monkeypatch.setattr(
        asyncio, "open_unix_connection", AsyncMock(return_value=(reader, writer)), raising=False
    )
    cfg = LLMConfig(provider="devin-acp", devin_socket="/run/test", model="example")
    task = asyncio.create_task(create_llm(cfg).complete([]))
    async with asyncio.timeout(2):
        while writer.write.call_count < 4:
            await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    frames = [json.loads(c.args[0]) for c in writer.write.call_args_list]
    assert frames[2]["method"] == "session/set_model"
    assert frames[2]["params"] == {"sessionId": "one", "modelId": "example"}
    assert frames[-1]["method"] == "session/cancel" and "id" not in frames[-1]
    writer.close.assert_called_once()


@pytest.mark.asyncio
async def test_catalog_and_routing():
    from mira.dashboard.model_catalog import active_backend, build_options, fetch_catalog
    from mira.dashboard.models_config import llm_config_for

    cfg = LLMConfig(provider="devin-acp", indexing_model="small", review_model="large")
    assert cfg.model == "devin-default"
    assert await fetch_catalog(cfg) is None
    assert [item["value"] for item in build_options(active_backend(cfg), None, "review")] == [
        "devin-default"
    ]
    for purpose, model in (("indexing", "small"), ("review", "large"), ("security", "large")):
        assert llm_config_for(purpose, cfg, use_dashboard=False).model == model


@pytest.mark.asyncio
async def test_schema_diagnostics_never_include_values_or_paths(monkeypatch, caplog):
    from unittest.mock import AsyncMock

    llm = provider()
    monkeypatch.setattr(llm, "_run", AsyncMock(return_value='{"sensitive":"hidden"}'))
    schema = {"type": "object", "properties": {"sensitive": {"type": "number"}}}
    with pytest.raises(LLMError, match="schema mismatch"):
        await llm._complete([], schema)
    assert "ACP schema mismatch rule=type" in caplog.text
    assert "sensitive" not in caplog.text and "hidden" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,field,limit,target",
    [
        ("qa_inspect", "report", 1800, 600),
        ("qa_review", "report", 700, 105),
        ("qa_design", "impact", 400, 120),
        ("qa_design", "rationale", 500, 200),
        ("qa_design", "line", 512, None),
    ],
)
async def test_qa_budget_is_guidance_only(tool, field, limit, target, monkeypatch, caplog):
    llm = provider()
    leaf = {"type": "string", "minLength": 2, "maxLength": limit}

    def wrap(value, spec=False):
        if field == "report":
            return {"report": value}
        if field == "impact":
            axis = {"private-axis": value}
            return {"impact": {"properties": axis} if spec else axis}
        item = {field: value}
        return {"cases": {"items": {"properties": item}} if spec else [item]}

    schema = {"properties": wrap(leaf, True)}
    tools = [{"function": {"name": tool, "parameters": schema}}]
    prompts = []

    async def run(prompt):
        prompts.append(prompt)
        return raw

    monkeypatch.setattr(llm, "_run", run)
    value = "private-value".ljust(limit, "🌟")
    raw = json.dumps(wrap(value))
    assert await llm.complete_with_tools([], tools) == raw
    guide = prompts[0].split(json.dumps(schema))[-1]
    assert f"2-{limit} characters" in guide
    assert (f"at most {target}" if target else "never abbreviate") in guide
    raw = json.dumps(wrap(value + "!"))
    with pytest.raises(LLMError, match="schema mismatch"):
        await llm.complete_with_tools([], tools)
    assert len(prompts) == 2
    assert f"tool={tool} field={field} length={limit + 1} limit={limit}" in caplog.text
    assert "private-" not in caplog.text
    tools[0]["function"]["name"] = "other"
    with pytest.raises(LLMError):
        await llm.complete_with_tools([], tools)
    assert prompts[-1].endswith(json.dumps(schema))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,rule,value,expected",
    [
        ("id", {"pattern": "^[a-z]+$"}, "PRIVATE", "rule=pattern tool=qa_design field=id"),
        (
            "targets",
            {"uniqueItems": True},
            ["private", "private"],
            "rule=uniqueItems tool=qa_design field=targets",
        ),
        (
            "steps",
            {"oneOf": [{"type": "string"}]},
            [{"private": 1}],
            "rule=oneOf tool=qa_design field=steps shape=array",
        ),
        (
            "steps",
            {"oneOf": [{"type": "string"}]},
            {"private": 1},
            "rule=oneOf tool=qa_design field=steps shape=object",
        ),
        ("private", {"type": "number"}, "private", "rule=type tool=qa_design field=other"),
    ],
)
async def test_design_diagnostics_are_bounded(field, rule, value, expected, monkeypatch, caplog):
    from unittest.mock import AsyncMock

    llm = provider()
    schema = {"properties": {"cases": {"items": {"properties": {field: rule}}}}}
    run = AsyncMock(return_value=json.dumps({"cases": [{field: value}]}))
    monkeypatch.setattr(llm, "_run", run)
    with pytest.raises(LLMError, match="schema mismatch"):
        await llm._complete([], schema, "qa_design")
    assert expected in caplog.text
    assert "private" not in caplog.text.lower()
    run.assert_awaited_once()

    caplog.clear()
    run.reset_mock()
    tools = [{"function": {"name": "qa_design", "parameters": {"type": "object", **schema}}}]
    if "uniqueItems" in rule:
        _, issues = await llm.complete_qa_candidate([], tools)
        assert issues == [("uniqueItems", field)]
        assert "schema mismatch" not in caplog.text
    else:
        with pytest.raises(LLMError, match="schema mismatch"):
            await llm.complete_qa_candidate([], tools)
        assert expected in caplog.text
    assert "private" not in caplog.text.lower()
    run.assert_awaited_once()


@pytest.mark.asyncio
async def test_nested_inspection_budget_is_guidance_only(monkeypatch, caplog):
    from unittest.mock import AsyncMock

    llm = provider()
    leaf = {"type": "string", "minLength": 8, "maxLength": 500}
    schema = {"properties": {"report": {"type": "object", "properties": {"effect": leaf}}}}
    run = AsyncMock(return_value=json.dumps({"report": {"effect": "private" * 72}}))
    monkeypatch.setattr(llm, "_run", run)
    with pytest.raises(LLMError, match="schema mismatch"):
        await llm._complete([], schema, "qa_inspect")
    assert "report.effect: 8-500 characters" in run.await_args.args[0]
    assert "field=report.effect length=504 limit=500" in caplog.text
    assert "private" not in caplog.text
    run.assert_awaited_once()


@pytest.mark.asyncio
async def test_design_shape_hint_follows_schema(monkeypatch):
    llm = provider()
    steps = {
        "oneOf": [
            {"type": "array"},
            {"type": "object", "properties": {"terminal": {"type": "object"}}},
        ]
    }
    case = {"steps": steps, "rationale": {"minLength": 1, "maxLength": 500}}
    schema = {"properties": {"cases": {"items": {"properties": case}}}}
    prompts = []
    raw = json.dumps({"cases": [{"steps": {"prefix": [], "terminal": {}}, "rationale": "test"}]})

    async def run(prompt):
        prompts.append(prompt)
        return raw

    monkeypatch.setattr(llm, "_run", run)
    assert await llm._complete([], schema, "qa_design") == raw
    assert "prefix array" in prompts[-1].split(json.dumps(schema))[-1]
    case["steps"] = {"type": "array"}
    raw = json.dumps({"cases": [{"steps": [], "rationale": "test"}]})
    assert await llm._complete([], schema, "qa_design") == raw
    assert "prefix array" not in prompts[-1]


async def test_qa_draft_diagnostics_are_opt_in_and_never_emit_answer(monkeypatch, caplog):
    llm = provider()
    schema = {
        "type": "object",
        "required": ["reason", "reviewed"],
        "properties": {
            "reason": {"type": "string", "maxLength": 5},
            "reviewed": {"type": "array", "uniqueItems": True, "maxItems": 1},
        },
    }
    tools = [{"function": {"name": "daylight_impact", "parameters": schema}}]

    async def run(prompt):
        assert json.dumps(schema) in prompt
        return raw

    monkeypatch.setattr(llm, "_run", run)
    raw = '{"reason":"secret-text","reviewed":["a","a"]}'
    original, issues = await llm.complete_qa_candidate([], tools)
    assert original == raw
    assert set(issues) == {
        ("maxLength", "reason"),
        ("uniqueItems", "reviewed"),
        ("maxItems", "reviewed"),
    }
    with pytest.raises(LLMError):
        await llm.complete_with_tools([], tools)
    assert "secret-text" not in caplog.text
    raw = '{"reason":"okay","reviewed":["a"]}'
    assert await llm.complete_qa_candidate([], tools) == (raw, [])
    raw = '{"reason":"okay","reviewed":["a"],}'
    assert await llm.complete_qa_candidate([], tools) == (raw, [("invalid-json", "other")])
    for raw in ("{}", "[]", '{"reason":"x","reason":"y","reviewed":[]}', '{"reason":1}', "NaN"):
        with pytest.raises(LLMError):
            await llm.complete_qa_candidate([], tools)
    tools[0]["function"]["name"] = "other"
    with pytest.raises(LLMError):
        await llm.complete_qa_candidate([], tools)


@pytest.mark.asyncio
async def test_qa_candidate_logs_only_fatal_overflow(monkeypatch, caplog):
    from unittest.mock import AsyncMock

    llm = provider()
    schema = {"type": "object", "additionalProperties": {"type": "string", "maxLength": 5}}
    tools = [{"function": {"name": "qa_inspect", "parameters": schema}}]
    draft = {f"private-{i}": "private" for i in range(8)}
    run = AsyncMock(return_value=json.dumps(draft))
    monkeypatch.setattr(llm, "_run", run)
    _, issues = await llm.complete_qa_candidate([], tools)
    assert issues == [("maxLength", "other")] * 8
    assert "schema mismatch" not in caplog.text
    run.return_value = json.dumps({**draft, "extra-private": "private"})
    with pytest.raises(LLMError, match="schema mismatch"):
        await llm.complete_qa_candidate([], tools)
    assert caplog.messages == [
        "ACP schema mismatch rule=maxLength tool=qa_inspect field=other length=7 limit=5"
    ]
    assert run.await_count == 2

    caplog.clear()
    tools[0]["function"]["name"] = "daylight_impact"
    with pytest.raises(LLMError, match="schema mismatch"):
        await llm.complete_qa_candidate([], tools)
    assert caplog.messages == ["ACP schema mismatch rule=maxLength"]
