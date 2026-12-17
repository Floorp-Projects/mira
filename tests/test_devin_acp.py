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
