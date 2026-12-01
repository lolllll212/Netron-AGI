# Warm verification workers (unreleased)

Pytest gates now share a lazy out-of-process `VerificationWorkerPool` (two worker
slots per owning application process). `evaluate_baseline_gates`, Gauge's pytest
gate and BranchRacer all converge on `operators.dark_state.run_pytest`; non-pytest
commands and branch generation remain unchanged. The process race executor is
still a real spawned process executor, not a thread replacement. Each spawned
branch process owns its own lazy verification pool; the two-slot cap is per
process, not a machine-wide process budget.

```python
from early_agi.core.race_parts.worker_pool import VerificationWorkerPool

with VerificationWorkerPool(max_workers=2) as pool:
    result = pool.run("/absolute/workspace", ["tests/test_cart.py"], timeout_s=30)
```

The pool result is `{returncode, stdout, stderr}`. The existing `run_pytest` adapter
retains its pass/false/unverifiable mapping, assertion extraction and constraints.
A timeout is returncode `None`, a worker crash is `-1`; both remain unverifiable,
not verified success or a fabricated test assertion. Failed workers are removed
and their slots respawn lazily on the next submission. Startup includes a bounded
60-second readiness handshake; the task timeout starts after startup/checkout.
Queue wait and startup are **not** included in task execution timeout. The
execution deadline includes sending the request, so pipe backpressure cannot
silently bypass it. Shutdown wakes queued callers and can interrupt startup;
interrupted submissions retire their child rather than reuse an unread result.

Every worker preloads pytest and stdlib `code` before entering a workspace. It
uses length-prefixed UTF-8 JSON and a separate duplicated protocol output handle;
candidate stdout/stderr, including fd-level writes, go to temporary files. Only
the last 4000 characters per stream are returned. Workers disable bytecode writes
and pytest cacheprovider/debugging, matching the existing test arguments. Each
run also uses an empty bytecode-cache namespace: disabling bytecode writes alone
would still allow reading stale pre-existing `.pyc` files. At startup an empty, isolated collect-only pass resolves lazy pytest builtins
and installed entry-point plugins before the baseline snapshot. Ordinary tasks
set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, avoiding repeat entry-point discovery;
installed plugins are warm in memory but their hooks are **not registered** for
ordinary tasks. Explicit `-p` arguments (including `PYTEST_ADDOPTS`) or
`PYTEST_PLUGINS` preserve normal task-time plugin loading and the caller's autoload
setting. Internal `no:cacheprovider`/`no:debugging` switches do not count as explicit
requests. Workspace-relative environment options are withheld from neutral boot
and restored for task execution. If verification relies on auto-discovered
plugins, request them explicitly or select the cold path.
After a run they restore cwd, environment, argv, path, warning filters and module
mapping, purge newly imported modules, invalidate import caches and collect cycles.
The cwd is neutral before replying so it does not pin a sandbox on Windows.

Timeout/crash shutdown kills POSIX process groups or uses Windows `taskkill /T /F`
followed by kill/wait, closes pipes and joins the reader thread. Explicit close,
context-manager exit, atexit and multiprocessing finalizers clean up pools.
A leaked new Python thread triggers worker retirement. IPC handles fragmented
reads/short writes; replies are schema-checked, and bootstrap failures return
structured crash results. A closed default pool is recreated on the next use. Windows CI covers the
same TemporaryDirectory and actual process race tests; local Linux results are
not a substitute for running Windows CI.

## Isolation boundary and opt-out

**This is not deterministic fresh-interpreter isolation for arbitrary code, and
it is not a security sandbox.** Module removal does not undo modifications to
baseline module objects, native libraries, signals, pytest plugins, open native
handles or all external side effects. Cooperative fixtures should clean up their
resources. Hostile candidates need OS-level sandboxing and fresh interpreters.
POSIX sessions/Windows process-tree termination are not a defense against a child
that deliberately escapes supervision. Captured temporary output can consume
disk space before timeout; no disk quota is imposed here.

Use `NETRON_DISABLE_WORKER_POOL=1` to retain the previous cold subprocess path
across all gates/race branches. `run_pytest(..., use_worker_pool=False)`,
`pytest_gate(..., use_worker_pool=False)` and
`evaluate_baseline_gates(..., use_worker_pool=False)` also select the cold path.
Public report schemas and deterministic modeled benchmark costs are unchanged;
real elapsed time is not substituted into the locked offline cost model.

```sh
PYTHONPATH=. python tools/time_worker_pool.py
NETRON_DISABLE_WORKER_POOL=1 python -m early_agi.bench --output /tmp/cold.json
python -m early_agi.bench --output /tmp/warm.json
python benchmarks/structural-cleanup/check_parity.py /tmp/warm.json
```

The timing helper uses 10 sequential trivial tests for each path, reports first
boot separately, and has no flaky speed assertion. Actual benefit depends on
plugins, import volume, candidate behavior, OS and pytest version. Pool size does
not make Python module mutation safe inside the supervisor: only workers run
pytest, never supervisor threads.
