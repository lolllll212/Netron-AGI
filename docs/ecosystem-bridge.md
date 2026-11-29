# Ecosystem bridge (Step 3)

The default runtime and benchmark remain offline and unchanged. Maintenance is
explicit: no daemon starts at import time, and none of these adapters constructs
an LLM client. Install only the protocol you use:

```sh
pip install -e '.[mcp]'       # official MCP Python SDK >=2.0
pip install -e '.[a2a]'       # official a2a-sdk >=1.3.1, ASGI server + HTTP client
pip install -e '.[bridge]'    # both
```

The core install still depends only on NumPy. Consolidation needs no extra.
Missing protocol dependencies produce an installation hint from the respective
CLI. The implementation was exercised with MCP 2.3.0 and a2a-sdk 1.3.1.

## Offline sleep

```sh
early-agi consolidate --sink /path/to/sink.sqlite3 --user-id alice --agent-id coder
# Equivalent standalone entrypoint; optionally repeat until Ctrl-C:
early-agi-consolidate --sink /path/to/sink.sqlite3 --watch-interval 300
```

A durable SQLite cursor selects new **commit observations**, including deduped
content committed under a new scope. Support counts distinct episode hashes,
not retries of the same commit. Passes serialize across processes. Eligible
observations have nonempty all-green gates, completed/successful status, and
`eta_cog >= 0.15`. Native `uv_state`/`gauge_collapse` observations qualify only
with `CRYSTALLIZE`; failed/pruned/unverifiable episodes do not become guidance.

Explicit `structural_signature` values are grouped deterministically. Native
records that did not archive a signature use MERA's topology-count encoder
(module count from archived coupling shape, plus gate count), **not a fabricated
reconstruction of the historical SVD**. Rich `trajectory` producers should archive
`structural_signature`, `completed`, `gates`, and optional `guidance` in their payload.
Two distinct observations support L1; four support L2. The best verified eta
selects the guidance; additional support or better guidance appends a replacement
and a `SUPERSEDED` edge with a separate reason receipt. History is never deleted.

Scoped MERA indexes and the cursor live alongside the sink as
`<sink>.mera-<scope-hash>.sqlite3[.cursor]`. Existing scoped rule/reflex records
are indexed from ColdSink. Supply the same user/agent scope to the server and
consolidator. Omitting scope is an explicit administrator-wide view, not tenant
authentication. Do not share filesystem access with an untrusted tenant.

ReflexLibrary supplies its existing continuous age/miss/surprise confidence
calculation. Maintenance restores persisted surprise state and archives changed
confidence/retirement receipts. Below-threshold reflexes remain in history but
are ineligible for matching; they are not destructively deleted. Hot operator
chains pass the existing Synthesizer isolated replay gate before fusion; no
model generates code. Rejected replay candidates remain evidence, not executable
promotions. Sink and MERA WALs receive `wal_checkpoint(TRUNCATE)` after the pass.
A busy reader can make `wal_checkpointed` false; retry later rather than treating
this as data loss.

The JSON receipt includes `promoted_rules`, `superseded_rules`, `decayed_reflexes`,
`retired_reflexes`, `promoted_operators`, `pruned_operators`, `wal_checkpointed`,
and `llm_tokens: 0`. Re-running against unchanged evidence does not duplicate
rules or support. Time-dependent decay may legitimately yield a later receipt.

## MCP: Claude Code and Cursor

```sh
cd /absolute/path/to/repo
claude mcp add netron-agi -- early-agi-mcp
# Explicit root and scoped memory:
claude mcp add netron-agi -- early-agi-mcp --repo /absolute/path/to/repo --user-id alice
```

Cursor `.cursor/mcp.json` (use absolute executable/root paths if its environment
does not activate your virtualenv):

```json
{
  "mcpServers": {
    "netron-agi": {
      "command": "early-agi-mcp",
      "args": ["--repo", "/absolute/path/to/repo", "--user-id", "alice"]
    }
  }
}
```

The official `mcp.server.MCPServer("netron-agi")` exposes exactly six tools:
`netron_scan_entanglement`, `netron_verify_gates`, `netron_snapshot`,
`netron_rollback`, `netron_recall_memory`, `netron_run_gauge`. Resources are plain
string URIs: `netron://sink/recent` (20 small commit receipts, not file contents)
and `netron://mera/rules` (active guidance). No elicitation callbacks, prompts,
model tools or server-initiated approval requests are registered. Runtime errors
are short `MCPError` values. `latest_only=False` allows explicit history recall.

```sh
early-agi-mcp --repo /path/to/repo --transport streamable-http --port 8765
# URL: http://127.0.0.1:8765/mcp (loopback only)
```

The server's configured root is an allowlist, not a caller-selected arbitrary
filesystem path. Rollback requires local `--allow-writes`. Gauge requires both
that server flag and tool `allow_writes=true` to apply a verified diff. Its
default is a read-only `EPISTEMIC_PROBE` registry on a disposable workspace.
Snapshots include file bytes and modes, a root/scope binding and content hash.
The default sink is `<repo>/.netron/sink.sqlite3`; override with `--sink` to use a
shared external store. Keep an internal sink inside `.netron`, not among source
files. Caller-supplied user IDs cannot switch the configured scope.

## A2A: peers, not tool calls

```sh
early-agi-a2a --repo /path/to/repo --user-id alice
# Explicit approval for peer-proposed code changes:
early-agi-a2a --repo /path/to/repo --allow-writes
```

The Agent Card at `/.well-known/agent-card.json` declares protocol v1.0, JSONRPC
(`/rpc`) and HTTP+JSON interfaces, and three skills: `governed-code-repair`,
`entanglement-audit`, `counterfactual-branch-race`. Official SDK routes handle
messages, task persistence during the process, state transitions and artifacts.
The default task store is in-memory: restart does not resume an A2A task;
ColdSink evidence survives. Streaming and push notifications are not advertised.

Send a user Message with one JSON text Part, for example:

```json
{"skill":"governed-code-repair","edits":{"src/example.py":"answer = 42\n"}}
```

Other commands:

```json
{"skill":"entanglement-audit"}
{"skill":"governed-code-repair","gauge":"relative/script.gauge"}
{"skill":"counterfactual-branch-race","candidates":[{"src/example.py":"answer = 0\n"},{"src/example.py":"answer = 42\n"}]}
```

Tasks move from submitted to working, then completed, failed, rejected or
input-required. A remote `allow_writes` field cannot approve itself. After local
approval, resubmit the intended command (with the interrupted task ID to continue
its task). Candidate patches are verified on isolated copies (up to four,
two workers), the first passing candidate in input order wins deterministically,
and its diff is verified again before committing. This is an offline patch race,
not an automatic model repair service. Completed repair Artifacts contain the
diff and verified ColdSink receipt. Failures return short constraints; cancel
joins any verifier worker and restores task state before reporting canceled.

For authentication set `NETRON_A2A_API_KEY` in the server environment and send
`X-Netron-Key` on requests. The public Agent Card advertises this scheme without
revealing the key. CLI non-loopback binding requires the key. Set `--base-url` to
the actual externally reachable address behind a trusted authenticated proxy;
never advertise `0.0.0.0` as a client URL.

### Outbound delegation

```python
from early_agi.a2a.delegate import A2ADelegateOperator
from early_agi.bridge.workspace import Workspace

operator = A2ADelegateOperator(
    Workspace("/path/to/repo"),
    allowed_urls=["https://specialist.example"],
    allow_writes=True,
)
operator.register(registry)  # WRITE OperatorSpec: Gauge write locks still apply
# Sync Gauge operator: registry.apply('a2a_delegate', url=..., task=...)
# Async embedding: await operator.delegate(url, task)
```

The specialist must return a completed Task with an Artifact data Part containing
`{"edits": {"relative/path.py": "complete content"}}`. Other terminal states,
missing patch artifacts and nonallowlisted URLs do not mutate the tree. Cards
cannot redirect to another origin. Supply an authenticated `httpx.AsyncClient`
when necessary; the caller retains ownership of injected clients. Specialist
claims of verification are never trusted: local DarkStateGate tests and a
ColdSink checkpoint/receipt are mandatory before primary mutation.

## Safety boundary and verification

These are **trusted local development adapters**, not OS security sandboxes.
Pytest imports and runs repository/candidate Python code with the server user's
permissions. Disposable directories prevent ordinary test-generated files from
polluting the primary tree, but cannot contain hostile Python, absolute-path
writes, subprocesses or network access. Run untrusted repositories/peers in an
external container with network/filesystem isolation. Do not expose either
bridge to the public Internet without that boundary and authorization.

Patches cannot change test files or pytest configuration to approve themselves.
Path traversal, managed-directory writes and symlink traversal are rejected.
Governed snapshots exclude `.git`, `.netron`, virtualenvs, caches, node_modules
and symlinks; limits are 2,000 files / 32 MB total / 4 MB per file. Empty
directories are not versioned. Binary snapshots restore losslessly; proposed
patches are UTF-8 text. Verifier timeout is bounded to 300 seconds per gate.

Cooperating bridge writers serialize using a cross-process SQLite workspace
lock. A durable pending checkpoint journals multi-file restoration. On an
interrupted commit, the next transaction using the original root/scope/sink
recovers before continuing. Exceptions restore the pre-operation bytes; the
ColdSink is append-only. Individual files use atomic replacement, **not** an
OS-wide atomic multi-file directory swap. External editors do not honor the
bridge lock; stop them during rollback/commit. Disk corruption or hardware
failure may still require manual recovery from the content-addressed checkpoint.

```sh
pip install -e '.[dev,bridge]'
pytest
ruff check .
ruff format --check .
python -m early_agi.bench --compact --output /tmp/bridge-benchmark.json
python benchmarks/structural-cleanup/check_parity.py /tmp/bridge-benchmark.json
```

Protocol tests use MCP v2 `Client(server)` and official A2A clients over HTTPX
ASGI transport. No listeners, provider credentials, external requests or LLM
tokens are needed. The optional bridge CI job covers Windows/Linux and Python
3.10/3.13; the core CI jobs intentionally do not install protocol extras.
