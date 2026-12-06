# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Gauge escrowed racing and trust-boundary commits (Stage 1)

- Add three minimal Gauge grammar extensions: `escrow(...)` keyword modifier on
  `race`, `commit_iff <expr>` trust-boundary gate, and recovery-only
  `on_fail { uncall; }` blocks; optional `;` statement terminators.
- Enforce escrow invariants statically in `checker.py` (share in `(0, 1]`,
  hard spawn-depth cap 2, token floor, read-only verification extern op
  required) and at runtime via `RACE_BRANCHES` refusal into the fail path.
- Add `COMMIT_GATE` opcode: commit only on certificate `PROVED`; `REFUTED`
  emits CEGIS feedback, `UNKNOWN`/missing certificates abort. The shared fail
  path reclaims unspent escrow, appends the failure to the ColdSink (WAL never
  rolled back) and cancels losing DECC edges when a schedule is attached.
- Add side-effect-aware bare `uncall;` trap-scope unwind; document the syntax
  in `docs/gauge.md` and `examples/netron_escrow_race.gauge`.

### Persistent repository search

- Add `.netron/index/` metadata-incremental Python fallback indexing with BM25,
  AST call conjunctions and package-relative import search, plus optional pinned
  Rust parallel parser/cache and BM25 kernels behind `_native`.
- Add opt-in `NETRON_REPOSEARCH=1` integration for scanning, localization and live
  signature source reuse; default offline behavior remains unchanged.
- Add fallback/incremental/parity/cleanup tests and native Windows CI coverage.
  Local Rust build, rustfmt and Windows native parity were verified with Rust
  1.100.0 and maturin 1.16.0.

### Opt-in live orchestration and candidate memory (Phase 3)

- Add `solve --live` DualTierRouter adapter, explicit per-model pricing, complete
  usage accounting, capped requests/tokens and fail-closed unknown billing.
- Host the guarded solver loop with GaugeVM governor control, durable ColdSink
  trace lineage and bounded fast-to-deep rollback escalation.
- Persist MeraGraph repair proposals as untrusted candidate reflexes only;
  replay requires current frozen-contract full pytest and rollback on failure.
- Keep scripted mode and all automated tests offline; document operational limits
  and pricing schema in [live solver usage](docs/live-solver.md).
- Scope live reproducer synthesis to explicitly named files (or the top 3 ranked
  files) under a 16,000-character cap with explicit truncation markers.
- Report malformed reproducer replies with the parse error plus a bounded reply
  preview, and allow one charged fast-to-deep fallback before aborting.

### Offline standalone solver (Phase 2)

- Add `early-agi solve --script ...` with deterministic prompt/import localization,
  frozen existing/generated test contracts, guarded bounded hunk tools, temporary
  ColdSink WAL rollback, explicit token/request budgets and unknown USD cost.
- Require full pytest acceptance; reject collection/import-only reproducers and
  prevent test tampering. Default to dry-run; apply checks source drift before
  verified replacements. No live model or reflex learning is added.
- Preserve existing CLI entrypoints and add `early-agi bench` / `trace` dispatch.
  See [usage and honest trust limits](docs/offline-solver.md).

### Verification/sandbox foundations (Phase 1)

- Add opt-in statically restricted plain/unittest smoke execution tagged
  `direct_fast`; pytest remains the default and only regression gate path.
- Share copy-isolated sandbox lifecycle between Workspace verification and races:
  clean detached worktrees, dirty copies preserving untracked/ignored source,
  narrow build exclusions and explicit worktree cleanup/prune fallback.
- Add rejection/write-isolation/teardown tests and mode-specific measured timing;
  Windows timing must be measured locally, not inferred from Linux results.

### Warm pytest gate workers

- Prewarm pytest builtins and installed plugins once before capturing the trusted
  baseline. Skip repeat plugin autoload for ordinary jobs, while respecting
  explicit plugin requests; preserve workspace-module purge and cache isolation.

- Add lazy pipe-connected verification processes with timeout/crash replacement,
  explicit/context-manager/atexit/multiprocessing cleanup, candidate-module purge
  and neutral-cwd restoration before replies. Integrate at the shared pytest gate
  used by baseline, Gauge and thread/spawned BranchRacer execution.
- Preserve tri-state gate schemas and modeled offline costs; retain cold subprocess
  execution via `NETRON_DISABLE_WORKER_POOL=1` or `use_worker_pool=False`.
- Harden cancellation, bounded IPC writes, reply validation, startup/close races,
  closed-default-pool recovery and stale pre-existing bytecode reads.
- Add real worker isolation/recovery and four-branch/two-worker race regressions,
  plus a measured cold/warm timing helper. Warm reuse is not a fresh-interpreter
  security guarantee; see [isolation limits](docs/verification-worker-pool.md).

### Native Phase 2 (projected SVD)

- Add standalone double-precision C99 Jacobi SVD with chi truncation, scaled
  energy error, rectangular/null-space handling and explicit error statuses.
- Add owned-buffer/GIL-released PyO3 bridge and automatic NumPy fallback; route
  only bounded-chi projected SVD calls to preserve randomized sketch semantics.
- Add standalone sanitizer tests, differential factor/backend tests, and a timing
  script. No native speedup or bitwise singular-vector equivalence is claimed.

### Real optional THRML sampler and Gauge LSP

- Replace the `ThrmlBackend` sampling alias with lazy, real THRML Ising EBM
  sampling behind `[thrml]`; use sequential independent singleton updates for
  general dense graphs, seeded sampling, and explicit unscaled energy reporting.
  Missing THRML raises an actionable error, never a mislabeled NumPy fallback.
  Preserve the historical `thrml_informed` name and NumPy relaxation operations.
- Add dependency-free `early-agi-gauge-lsp` stdio diagnostics using Gauge's parser
  and checker, full-document sync, UTF-16 spans, and shutdown/exit lifecycle.
  The server does not execute programs or access document URIs on disk.
- Validate sampler counts/seeds strictly and reject JAX precision overflow.
  Recover LSP sessions after invalid JSON/requests, contain parser recursion,
  bound document storage, and enforce notification/request lifecycle semantics.
- Harden release transport with strict headers/duplicate-key rejection and short
  write handling; add help/version and fresh-venv installed-wheel smoke coverage
  across Linux/Windows Python 3.10/3.13. Expand optional THRML CI to 3.10/3.13.
- Add real optional sampler integration tests/CI and framed subprocess LSP tests.

### Native acceleration

- Add the optional `netron_native` PyO3/rayon extension backed by a standalone
  C99 SHA-256 and CRLF-normalization kernel. ColdSink digests and coupling
  discovery dispatch through `early_agi._native`, with byte-identical pure-Python
  fallbacks and differential parity/timing tests.
- Harden native walking against symlinks, Windows junction loops, and unreadable
  file diagnostics; add binary/mixed-line-ending, import-scanning, and
  native-vs-fallback coupling regressions. Bound repository `.py` discovery
  before the single AST pass, reject symlinked modules identically in native and
  fallback scanners, and fix a canonical SHA-256 chunk-boundary stack overflow
  with ASan/UBSan tests. CI builds and tests the extension on Linux and Windows
  across Python 3.10/3.13, checks native-enabled offline benchmark parity, and
  keeps the main matrix on the pure-Python fallback.

### v0.5.0 Track 2

- Split live evaluation and deterministic fixture packs behind compatible façades.
- Add `early-agi-gauge trace [run_id|latest] --sink PATH --limit N --json`
  for compact chronological WAL receipts and window token/rollback totals.
- Scope CLI/MCP Gauge runs; close SQLite resources deterministically and bound
  MCP recall/Gauge payloads without source/patch dumps. Add sequential-call and
  Windows-compatible temporary-directory cleanup regressions.
- Update checkout/setup-python Actions to v7 as requested; document Windows
  `.venv-313` stdio setup in [Track 2 instructions](docs/v0.5.0-track2.md).

### v0.5.0 Phase 1

- Live race arms escalate sequentially before racing; separate deep-tier stall
  evidence gates two distinct deep-only candidate strategies within shared caps.
- Persist live branch edits/receipts in WAL ColdSink with winner/pruned MERA
  lineage and closed leases. Filter branch constraints; correct reflex governance
  probe flags without changing the offline cost model.
- Add explicit exact vs perturbed Pass 2 modes and audited structural-guidance
  exposure; `alpha_equivalent_v2` retains original task wording and test/literal
  contracts without v1 arithmetic wrappers or asymmetric added tests.
- Replace saturated live signatures with normalized name-free production AST
  shapes. Expose genuine structural ties instead of selecting arbitrary module
  guidance. Default offline signature/scoring behavior remains unchanged.
- Add first/second/overall solve rates and normalize lineage/memory file stems.
  Legacy first-pass `solve_rate` remains backward compatible. No causal
  transfer or new live-model performance claim is made from offline tests.


- Harden live candidate-schema rejection: preserve successful provider usage,
  reject malformed edits without harness errors, and retain weak-tier escalation.
- Document the single eight-task/two-pass `langua-super-perturbed-v3.json` run:
  baseline 6/16 (37.5%), both adaptive dual-tier arms 16/16 (100% observed).
  Baseline spent 22,595 total tokens (3,766/solve); plastic spent 29,133
  (1,821/solve), race spent 28,044 (1,753/solve). Both Netron arms use an
  additional 120B reframer and spent more total tokens than the weak-only
  baseline; lower tokens/solve is not an isolated architecture or cost effect.
  Retrieval and ambiguity suppression behaved as intended; race gating avoided
  speculative launches (0 races), not a demonstration of live racing advantage.
- Disclose Pass 2 control parity: baseline improved from 2/8 to 4/8, with token
  speedup 1.181x versus plastic's 1.186x and race's 1.099x, consistent with a
  surface-form effect or sampling variation. This single run does not isolate a
  causal memory-transfer benefit. A matched, repeated memory-on/off ablation
  with identical policy/models/budgets/tasks and only guidance varied is needed.
  AST-isomorphic hard fixtures intentionally tie; live deep-stall multi-branch
  execution remains covered by offline scripted tests, not this ledger.
  See [full evidence, validation and limits](docs/v0.5.0-phase1.md).


## [0.4.0] — 2026-11-26

### Fixed

- Offline demo output now uses ASCII `bounded-chi` display labels so redirected
  Windows cp1252 stdout does not raise `UnicodeEncodeError`. Added full demo
  subprocess regression coverage for default, CLI and environment backends
  under strict cp1252 encoding; no UTF-8 environment workaround is required.

### Added

- Upgrade 2: additive scoped ColdSink v3 WAL storage, expiring branch leases and
  atomic single-winner commits; immutable MeraGraph SUPERSEDED/MERGED history.
- Offline parallel branch racer with isolated worktrees/copies, gate-green eta
  ranking, mocked transport and an opt-in third `--race` benchmark arm.
- Gauge `race` primitive, `examples/netron_race.gauge`, and typed
  `GaugeRunResult.races` outcomes (omitted from legacy no-race JSON).
- Hardening tests for spawned four-process WAL contention, raw/compressed v2
  migration, persisted lineage, real git-worktree teardown, all-fail source
  immutability, mocked worker pickling and the three-arm benchmark. Explicit
  Ubuntu/Windows CI coverage; default offline benchmark parity remains locked.

- Added `benchmarks/structural-cleanup/`: the pre-refactor offline A/B JSON report and summary, the identical post-refactor report, explicit locked metrics in `parity.json`, and a stdlib-only `check_parity.py` verifier. Added `docs/architecture-boundaries.md` documenting the unchanged `ColdSink`, pure-Python AST coupling, and optional THRML seam contracts.
- Added a byte-level equality assertion in `tests/test_ab_benchmark.py` so the packaged `early_agi/bench/netron_plastic.gauge` and `examples/netron_plastic.gauge` cannot silently drift.
- Added `early_agi/bench/`: a focused offline/live A/B repair benchmark with real multi-file Python bug fixtures, a pluggable `PatchRouter` seam, deterministic offline and opt-in OpenAI-compatible routers, transactional workspace gates, `netron_plastic.gauge` + `bounded_chi` orchestration, `ReflexLibrary` replay, and a `python -m early_agi.bench` stress CLI. It reports discovery@k, sequential zero-forgetting retention, repeat-task reflex speedup, real `eta_cog`, tokens, rollbacks, and gate constraints.
- Added `tests/test_ab_benchmark.py` covering the three A/B curves, offline/no-network execution, real fixture failure-to-fix gates, the live router prompt seam, and the packaged Gauge program.
- Added `docs/benchmark.md` and the `early-agi-bench` console script; packaged `early_agi/bench/netron_plastic.gauge` as wheel data and documented the CLI in README, Gauge docs, and SECURITY.
- Added `early_agi/core/adaptability.py`: minimal pytest/Z3 failure-to-constraint distillation, stratified ColdSink episode sampling, scale-invariant topology signatures, a SQLite-backed `DirectivePool`, and exactly three offline benchmark curves.
- Added `tests/test_adaptability_bench.py` and `tests/test_adaptability.py` covering discovery@k under mid-task shift, zero-regression retention across 10 sequential tasks, cold-start `eta_cog` transfer on unseen topologies, and the three integration pillars.
- Added `early_agi/core/plasticity.py`: NumPy-only `AdaptiveThresholds` / `HomeostaticRegulator`, structural `AnalogicalMatcher`, `AutonomyProfile` / `UserCoAdapter`, and `SynapticDecay` with fast weights.
- Added compatibility alias `KernelDirective` and `Directive.EPISTEMIC_PROBE`; high-novelty first ticks now request read-only epistemic probing before crystallisation.
- Added `OperatorRegistry.epistemic_probe()` and a read-only `inspect_deps` operator; probe calls skip mutating specs and isolate writes.
- Added Gauge `plastic govern`, `on high_novelty`, `probe ... with [...]`, and `recall analogy where similarity >= ...` syntax, plus `examples/netron_plastic.gauge`.
- Added structural signatures to MERA L1/L2 promotion, persisted `analogy` nodes, `MeraGraph.best_analogy()`, and `ReflexLibrary.analogical_hint()`.
- Added implicit user-feedback records in `ColdSink`, live profile injection into `DualTierRouter` / `ScriptedRouter`, and adaptive session risk/probe handling.
- Added `tests/test_plasticity.py` and `tests/test_gauge_plasticity.py`, documenting the five upgrades and Gauge syntax end to end.
- Added `EARLY_AGI_DIRECTIVE_DB`, parameterized router directives, ColdSink post-mortem mutation/evolution, and held-out `eta_cog` retention for adaptation policies.
- Added Gauge manifold `constraints` / `active_constraints`, `GATE_PROJECT` constraint distillation, and `EPISTEMIC_PROBE` preflight before mutating `OP_APPLY` instructions.
- Added `EARLY_AGI_BACKEND` / `Settings.backend` and `--backend` selectors for `classical_svd`, `bounded_chi`, and the `thrml` adapter seams.
- Wired the selected backend through `build_runtime()`, `GaugeVM`, Gauge results, and the offline demo; added an optional `[thrml]` extra and CI smoke coverage.
- **Gauge**, a custom cognitive and thermodynamic orchestration language: span-tagged lexer/AST/parser, static algebra and reversibility checker, safe tri-state expression evaluator, compact bytecode IR/compiler, hybrid VM, CLI (`python -m early_agi.gauge`), docs, and `examples/netron_solve.gauge`.
- Gauge Step-4 replay-gated operator synthesis: isolated `python -I` benchmarking against recent high-drag cold-sink episodes, strict `eta_cog` improvement, green `DarkStateGate` checks, promotion records, and optional router-authored candidates.
- Gauge VM decomposition: `builtins.py`, `state.py`, `traps.py`, `instructions.py`, `results.py`, and `errors.py` leave `vm.py` as the bytecode dispatcher.
- Pure-Python `bounded_chi` relaxation backend with randomized/iterative rank-capped truncation, streaming MPDO-style updates, deterministic two-colour Ising block-Gibbs sampling, and optional THRML adapter seams (`thrml`, `thrml_informed`).
- Deterministic operator-chain reflexes in `memory/reflex.py`: repeated gate-green extern-op chains fuse into registry operators and MERA nodes linked to source ticks.
- Split Gauge test modules for parser precedence/spans/malformed syntax, checker algebra/no-leak/reversibility, compiler IR lowering, VM trap escalation/collapse replay, replay-gated synthesis, and bounded-χ backends.
- `Settings.build_runtime()`, strict environment validation, `.env` loading, explicit `EARLY_AGI_LLM_ENABLED` opt-in, and complete wiring of physics/storage/scan settings into the demo.
- Real Z3 SMT-LIB2 solving with `unsat`/`sat`/`unknown` mapped to true tri-state verifier results.
- `docs/gauge.md`, `CONTRIBUTING.md`, `SECURITY.md`, and an MIT `LICENSE`.
- Regression tests for Gauge parsing/checking/compiling/running, transactional rollback, allowlists, task-aware reflexes, config, JSON extraction, backend use, cold-sink metadata, wildcard commutator audits, semantic shift artifacts, and deep-tier cost accounting.

### Changed

- **Benchmark-gated structural cleanup**: consolidated `core/plasticity.py` and `core/adaptability.py` into one `core/adaptation/` boundary (shared surprise EMA, one scale-invariant signature encoder, directive pool, constraints, episodes, and three-curve benchmark), and decomposed `session.py`, `gauge/instructions.py`, `gauge/synthesizer.py`, and `core/kernel.py` into single-responsibility modules under `session_parts/`, `gauge/instruction_parts/`, `gauge/synthesis_parts/`, and `core/kernel_parts/`. The original modules remain public compatibility façades with unchanged re-exports, class identities, module-level monkeypatch seams, and behaviour.
- The offline A/B CLI was run before and after the cleanup with `--tasks 10 --k 4 --timeout 60 --compact`; the full post-refactor JSON report is byte-for-report identical to the baseline. `eta_cog` curves, `success@k`, rollback counts, and repeat-task reflex speedups are unchanged (`repeat_token_speedup=7980.0`, `reflex_hits=7`, `network_calls=0`).
- The A/B benchmark keeps architectural boundaries explicit: no duplicate surprise/novelty tracker, no ColdSink schema migration, no AST-coupling rewrite, and no THRML import; benchmark scoping lives in temporary payloads/sink metadata and the shared `core/adaptation/` + `core/governor.py` state is the single source of truth.
- CI now smokes `python -m early_agi.bench --help`, and the wheel check verifies that the packaged `netron_plastic.gauge` program is included.
- `ThermodynamicGovernor` keeps fixed thresholds by default and, when plasticity is enabled, derives live `eta_min`, `eta_high`, `tau`, `chi_max`, novelty, exploration patience, crystallization bias, and probe policy from surprise, analogy similarity, and risk.
- `EarlyAGIKernel.tick()` accepts `predicted_drop`, `analogy_similarity`, `risk_level`, and `probe_completed`, persists plasticity checkpoints, and releases probe locks after read-only measurements; `engage_probe_lock()` enforces READ/VERIFY-only registry access.
- `GaugeVM` emits a preflight `EPISTEMIC_PROBE` after setup and before any mutating body op; `GATE_PROJECT` distills failed gates into active manifold constraints for the next tick.
- `MeraGraph.put_node()` stamps every L1/L2 node with a structural signature and decomposition strategy; `coarse_grain()` emits path-independent guidance nodes and `recall_decomposition_strategy()` recalls at cosine ≥ 0.75.
- `gauge/synthesizer.py` uses stratified historical replay plus a held-out new-task case, promotes only on average new-task `eta_cog` gain with non-degrading historical `DarkStateGate` pass rates, and gates fused/reflex promotion behind the same replay.
- `ReflexLibrary` replaces binary active/retired behavior with continuous confidence weighted by recency, surprise, and fast-weight drift.
- `CompiledReflex` carries confidence; `ReflexLibrary` skips faded habits and time/surprise-weighted fast weights archive outcomes in `reflex_outcome`.
- `AgentSession.turn()` accepts `user_overrode`, archives rejected edits/reverts/overrides/prompt brevity, and feeds the live profile into router system briefs.
- `GaugeRunResult` now reports `run_index`, fused-reflex summaries, rich synthesis replay metadata, and a `plasticity` section.
- Gauge expression built-ins, workspace/manifold state, trap evaluation, inverse-stack rollback, and opcode handlers are no longer embedded in the VM dispatcher.
- `docs/gauge.md`, `README.md`, `SECURITY.md`, and this changelog now describe the replay gate, bounded-χ backend, and optional THRML seam.

### Fixed

- `examples/netron_plastic.gauge` now evaluates `ast_check(p.files)`, `pytest_run(p.targets)`, and `p.has_regressions` against the candidate view, so the plastic example verifies real workspace files instead of returning unverifiable gates on the manifold object.
- The A/B benchmark removes stale `__pycache__` before local verifier runs, preventing full-file fixture edits from being shadowed by bytecode compiled before the patch.
- Gauge `recall sink` now includes `gauge_collapse` records regardless of the infrared collapse scale, so `collapse -> sink` can be replayed on later ticks.
- Enforced the brief file allowlist in both live-router parsing and the session write path.
- Made edit batches transactional: partial write failures restore workspace bytes, kernel checkpoints, gate state, and registry bookkeeping.
- Reconciled gate state after recall/revert so a rolled-back branch cannot award the same verified bits twice.
- Enforced the coordinate-shift write lock at the actual `write_file` registry boundary; `run_shell` is now disabled by default.
- Preserved tri-state verifier outcomes and fixed wildcard write-race auditing without `KeyError`.
- Made reflex matching task-aware while retaining exact pre-state hashes and expected gates.
- Added semantic verification of shift artifacts (false invariants, unsafe sources, and mutating operators are rejected) and charged deep-tier tokens/latency to `eta_cog`.
- Fixed noisy JSON array extraction and provider usage totals.
- Cold-sink identity now retains all metadata commits, persists compression format, and losslessly encodes bytes in canonical JSON.
- `MeraGraph.coarse_grain()` now uses the backend `truncate()`/`left_basis()` contract instead of a hard-coded SVD call.
- Improved coupling scanner resolution for qualified imports/calls and explicit scan truncation reporting.
- Handled non-UTF-8 source files without crashing brief construction; aligned CI and dev-tooling versions.

## [0.3.0] — 2026-11-26

Reflex compilation: memory that makes the loop cheaper without making it less
verified.

### Added

- `early_agi/memory/reflex.py`: compiles a repeated, gate-passing edit batch into
  a replayable procedure (`min_support=2` by default), pins it to the exact
  pre-state hashes it was learned on, and retires it after two misses.
- `AgentSession(reflexes=...)`: a matching reflex replaces the router call, so a
  replayed turn spends zero tokens; its edits still face the same gates, and a
  replay that cannot reproduce its expected gates is restored before the turn
  ends (`status="reflex_reverted"`).
- `AgentSession.compile_reflexes()` for off-hot-path consolidation.
- `applied_edit` traces, archived only for edits that survived the gates, giving
  the compiler its evidence base and each reflex lineage back to its ticks.
- `MeraGraph.sources()` for inbound `compiled_from` edges.
- Demo section 6: two learning turns compile into a reflex that then fires with
  `ScriptedRouter(strict=True)` and an empty call list.

### Fixed

- The cold sink is content-addressed and idempotent, so two identical edits on
  identical pre-states collapsed into one record and could never reach
  `min_support`. Records now include their tick in the payload: repeating a fix
  is a second observation, not a duplicate.

## [0.2.0] — 2026-11-25

The deterministic agent loop, end to end.

### Added

- Cold sink with append-only triggers, re-hashed reads, exact undo and lineage.
- SVD spectral entropy sensor with a volume-law detector and truncation error.
- `eta_cog` governor over verified bits per unit cost (tokens, tools, branches).
- `RepoScanner`/`CouplingMatrix`: an explicit bipartite entity × constraint
  incidence matrix from imports and call counts (no random embeddings).
- Operator registry with a commutator matrix and write isolation.
- Dark-state verifiers: AST syntax, ruff, pytest, and an optional Z3 gate with
  tri-state results (`pass` / `fail` / unverifiable ⇒ neutral).
- MERA store: scale-indexed SQLite renormalisation plus deterministic L0→L1
  consolidation.
- Stdlib-only OpenAI-compatible chat client and a dual-tier fast/deep router.
- `AgentSession`: scan → brief → execute → snapshot → write → tick → revert.
- Offline demo and 52 tests.

### Fixed

- The governor sketch compared `eta <= eta_high`, which made `CRYSTALLIZE`
  unreachable; the ladder now uses `eta < eta_high` with a two-tick stall window.

## [0.1.0] — 2026-11-25

### Added

- Initial kernel sketch: cold sink, entropy sensor, governor, tick loop, and the
  swappable `RelaxationBackend` interface with a numpy SVD implementation.

### Path A development

- Added stall-gated offline racing with an independent sequential/reflex archive,
  explicit failed-progress evidence, and retained failed-attempt token costs.
- Split the offline racer behind its compatible facade into race models, sandbox
  lifecycle and coordinator modules; added multi-module invariant stress fixtures.
- Added NIM-compatible environment aliases, strict text roles, Retry-After/jitter
  retries, shared pacing and an opt-in eight-task live evaluation command. Live
  tests use mocked HTTP only. No live model performance claims or results.

### Live evaluation reliability

- Added timestamped task/request/grading progress, 15-second waiting heartbeats,
  redacted transport error details, and atomic per-task/interrupt checkpoints.
- Added a shared transport-failure circuit, explicit retry controls (live default:
  zero retries), live timeout default of 180 seconds, and incomplete-run exit codes.
- Added `--smoke` (one task/pass/arm/candidate), task/pass/arm selectors, and schema
  v2 completion/validity metadata so connection failures are not published as
  model-performance comparisons. Checkpoints preserve results but do not resume.

### Live scoring and telemetry correction

- Added schema v3 resource-normalized external task scoring shared by every live
  arm, with fixed end-to-end gate-completion credit and cumulative failure/branch
  costs. Report first-pass and overall means, including reflex replay; preserve
  original Gauge governance scores/directives separately. Offline parity is unchanged.
- Removed blank live constraints and stale task-preflight flags; closed passing
  attempts expose terminal CRYSTALLIZE. Zero-token reflex replay no longer yields
  an invented finite token-speedup ratio.
- Added an offline re-scoring command preserving source evidence and experiment
  validity flags, without overwriting the original report or making API calls.

### Live race failure fixes

- Release in-flight token leases in `finally` for timeouts, errors and interrupts;
  keep uncertain provider consumption separately budget-charged, including failed
  attempts before a successful retry. Release unused retry-slot reservations.
- Measure failed live request elapsed latency and verify jittered read-timeout
  retries. Switch failed speculative batches to sequential execution when remaining
  budgets and the transport circuit permit it; never grant extra turns.
- Emit null rollback-savings deltas for partial/mismatched arms. Passing race
  winners no longer inherit losers' rollback flags; branch/trigger metadata and
  actual rollback event totals preserve the full audit trail.

### Step 3 — optional ecosystem bridge

- Add explicit zero-LLM `early-agi consolidate` / `early-agi-consolidate` with
  scoped commit cursors, recurring structural L1/L2 promotion, append-only
  supersession, reflex decay receipts, replay-gated fusion and WAL checkpoints.
- Add official MCP v2 `MCPServer` adapter with six small tools, two read-only
  resources, stdio default and loopback Streamable HTTP.
- Add official A2A v1.0 JSONRPC and HTTP+JSON routes, Agent Card, locally approved
  task execution, isolated candidate patches, receipts and cancellation cleanup.
  Outbound specialist artifacts must pass local gates before commit.
- Isolate SDKs in `[mcp]`, `[a2a]` and `[bridge]` extras. Add in-memory/ASGI tests,
  spawned consolidation checks and optional Windows/Linux CI coverage. Core
  runtime defaults and the deterministic benchmark cost model are unchanged.
