# Phase 1: verification and sandbox foundations

## Opt-in smoke execution, not a regression oracle

`VerificationWorkerPool.run(root, ["tests/test_simple.py"], allow_direct=True)`
requests the direct runner. Default `allow_direct=False` is unchanged. Normal
pytest gates, Gauge and BranchRacer do not opt in. Worker replies carry
`verification_mode="direct_fast"` or `"pytest_full"`. The direct runner's pass
must never be used as full regression evidence. Transport errors/timeouts are
non-passes, not evidence that a requested direct smoke completed.

Eligibility is intentionally narrower than general pytest collection: explicit
Python file targets within the repository, no repository conftest, no pytest
configuration, no pytest imports/references anywhere in scanned Python sources,
no explicit/environment plugin requests, no decorators/arguments/generators on
plain test functions, or simple `unittest.TestCase` classes containing only
self-only test methods. Tests with class fixtures, helper declarations, custom
collection, async tests or unknown top-level statements fall back to pytest.
Static inspection is limited to 500 Python files; larger repositories fall back.
No candidate dependency is imported merely to decide eligibility. Direct errors
remain direct-mode failures; tests are not rerun after partial execution.

These checks are conservative, not proof against dynamic or adversarial Python.
The warm worker remains a cooperative execution boundary, not an OS sandbox.
The existing module purge, neutral cwd, bytecode-cache namespace, timeout and
worker retirement mechanisms are retained. Plugin prewarming is unchanged.

## Safe repository materialization

`Workspace.sandbox()` is a context manager returning `(path, mode)`. Clean Git
roots use detached worktrees only when all nonexcluded source is committed:
ignored-but-present source also forces a copy, preventing silent omission.
Dirty/non-Git trees use isolated `shutil.copytree` copies. Both paths reject
source symlinks/reparse points rather than following external content. Hardlinks
are never used. Race sandbox materialization shares this implementation.

Exclusions are `.git`, `.venv*`, `__pycache__`, `node_modules`, `.pytest_cache`,
and specifically `native/netron_native/target` (not every directory named target).
`.netron` is also excluded deliberately: it is runtime state/leases and may contain
a recovery journal, not source; copying it would corrupt sandbox workspace
identity. Untracked and ignored ordinary source files are otherwise preserved.
Workspace snapshots retain existing policy size limits; this is not a promise of
millisecond clones for arbitrary repositories. Existing `copy_to()` remains a
plain independent copy because its caller does not own a worktree lifecycle.

Cleanup occurs after synchronous gate replies, which restore worker cwd and
close captured-output handles before returning. Worktree removal is attempted
first; failure triggers filesystem removal and `git worktree prune --expire now`.
Cleanup errors are not silently ignored. Do not exit a sandbox context while a
caller-owned concurrent job still uses it. This lifecycle does not protect
against uncooperative code retaining arbitrary native handles.

## Validation and timing

`python tools/time_worker_pool.py` reports host platform, worker boot, cold pytest,
warm pytest and opt-in eligible direct means over ten runs, without a speed gate.
Full regression uses pytest only. Tests exercise direct rejection, dirty-copy
source preservation, detached-worktree write isolation and metadata teardown;
they are platform portable, including Windows CI. Linux timings do not establish
Windows performance. Run the timing helper on the actual Windows environment
before making Windows latency claims.

Phase 1 stops here: no standalone solver, generated acceptance tests, autonomous
editing loop, provider calls, or changed benchmark cost/scoring model is added.
