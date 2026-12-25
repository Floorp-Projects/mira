# Static reviews with Devin ACP

Use a trusted deployment config (server `--config`, or CLI `--config` with
`--trust-execution-settings`). Never pass that flag with a checkout's YAML.
Repository overlays cannot change the ACP launch, endpoint, model or limits.

```yaml
llm:
  provider: devin-acp
  model: devin-default
  devin_command: /usr/local/bin/devin
  devin_timeout_seconds: 270
  devin_concurrency: 2
```

Each call starts `devin acp --agent-type summarizer --process-model in-process`
with an empty workspace. We use the tool-free agent even for reviews because
the CLI's review agent includes shell tools. Mira supplies the diff, context,
instructions and output schema. Only final text chunks count. Schema violations,
tool events and unfinished turns fail closed. Mira still performs parsing,
severity filtering, deduplication and self-critique. No agentic exploration,
native function calling, sampling controls, reasoning controls, provider fallback
or token budgets are available. Token counts are estimates.

Mira resolves `review_model`, `security_model` and `indexing_model` as usual.
Stdio passes the selected model via `--model`. With a Unix socket an explicit
model requires `session/set_model` support. On workers without it use
`devin-default` and pin `--model` on the worker if necessary. The dashboard
accepts free-form IDs. Use a single event loop per service. Each process has
its own concurrency limit.

For a trusted local smoke test, set `MIRA_DEVIN_CREDENTIALS` to the path of
a private Linux Devin `credentials.toml` outside the repository. A transient
copy goes into the worker's private data directory. The source stays unchanged.
The standalone stdio process shares the caller's OS privileges. **Use isolated
workers for untrusted PRs.** No MCP servers or filesystem/terminal capabilities
are offered. Permission requests are cancelled. ACP alone cannot sandbox a CLI.

## Linux deployment without publishing

These example systemd units use one private Unix socket and a fresh service
per connection. Tested with Devin CLI 3000.17.20. Adapt paths to your host.

1. Create a dedicated `mira` system user. Install Mira with
   `uv sync --frozen --extra serve --no-dev` at `/opt/mira/current`.
   Install `mira.yaml` under `/etc/mira`. Keep code and units root-owned.
2. Build a minimal read-only root at `/opt/mira/rootfs` with the pinned
   CLI at `/usr/bin/devin`, `cp` and `chmod`, their runtime libraries,
   CA certificates, empty `/etc/hosts` and directories `/dev /proc /sys
   /run /tmp /workspace`. Exclude shells, source trees, service sockets and
   GitHub credentials. Supply a root-only `/etc/mira/credentials.toml` via
   the host's secret manager. systemd copies it into private runtime storage.
   Reauthenticate at the source when needed. Worker updates are discarded.
3. Resolve the required Devin endpoints on the host. Put IPv4 address/name
   pairs in `/etc/mira/hosts` and add matching `IPAddressAllow=` entries in
   a `[Service]` drop-in for `mira-acp@.service`. The unit denies all IPs by
   default. Refresh both together when addresses change. Verify cgroup BPF
   support and egress policy before use. IP filtering cannot distinguish
   hosts sharing an address. Use a filtering proxy for hostname enforcement.
4. Install the three units in `/etc/systemd/system` and run
   `systemctl daemon-reload && systemctl enable --now mira-acp.socket mira.service`.
   Keep `MaxConnections` aligned with `devin_concurrency`. Worker CPU, memory,
   task and lifetime limits apply per connection. Set the client timeout below
   the worker lifetime. Workers exit on disconnect or at the hard deadline.
5. Check `curl -fsS http://127.0.0.1:18746/health`, `systemctl status mira-acp.socket`
   and `journalctl -u mira.service`. Worker stderr is discarded. Run the
   opt-in synthetic review as `mira` from the install directory with
   `MIRA_DEVIN_SOCKET=/run/mira-acp.sock .venv/bin/python scripts/smoke_devin_acp.py`.
   This consumes inference quota. Health alone does not test authentication.
   The local server restarts on failure. Interrupted reviews are not replayed.

The supplied local app has no platform credentials and returns 404 for GitHub
webhooks. For live reviews replace the local service command with Mira's
normal `mira serve --config /etc/mira/mira.yaml`, configure GitHub App secrets
only for Mira, and allow Mira's GitHub traffic. Keep the worker restrictions.
Subscribe to pull request events. Existing dispatch accepts other bots' PRs
and suppresses Mira's own events. Repository filters and draft rules still apply.

If the GitHub App is public, set `github.allowed_installation_owners` in the
trusted deployment config (or a non-empty
`MIRA_GITHUB_ALLOWED_INSTALLATION_OWNERS` environment value) to the approved
account or organization logins. Mira resolves the owner from the expanded
installation account or the event's repository owner before registration,
indexing, review dispatch or analytics writes, and drops all other signed
deliveries. Repository `.mira.yaml` files cannot widen this list. Leaving
the list empty preserves upstream behavior and is appropriate only for
private/internal apps or another upstream proxy boundary. The example `mira.yaml`
allows `Floorp-Projects` and `Sapphillon`.
