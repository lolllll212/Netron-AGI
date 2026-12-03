# Phase 3: opt-in live solving and untrusted cross-session memory

Scripted `early-agi solve --script repair.json ...` remains offline and unchanged.
Nothing calls a provider unless `--live` is explicit. Automated tests use fake
clients only; no API credentials or paid network calls are needed for validation.

```sh
export OPENAI_API_KEY=...
early-agi solve --repo . 'fix pricing total' --live \
  --fast-model your-fast-model --deep-model your-deep-model \
  --base-url https://opencode.ai/zen/v1 \
  --pricing-file prices.json --max-cost-usd 0.50 \
  --max-tokens 20000 --max-requests 12 --dry-run --json
```

`OPENAI_BASE_URL` supplies the endpoint when `--base-url` is absent. Custom
OpenAI-compatible `/chat/completions` providers are supported; no endpoint or
model discovery call happens implicitly. Models must be explicitly named.
Review untrusted repository content before sending it to an external service;
localized sources/observations may be transmitted. Secrets are blocked from
solver tools, but repository source itself can contain sensitive information.

## Explicit pricing, no guessed billing

The pricing file is an object keyed by **exact requested model ID**. Rates are
USD per million tokens, supplied by the user, not defaults embedded in Netron:

```json
{
  "your-fast-model": {"input": 1.0, "output": 3.0, "cached_input": 0.5},
  "your-deep-model": {"input": 4.0, "output": 12.0}
}
```

The numbers above illustrate the schema only, not current vendor prices. Omitting
`cached_input` charges the explicit input rate. Reasoning tokens are included in
completion tokens, and cached tokens in prompt tokens; neither is counted twice.
Every reply is charged **before** parsing actions, including malformed responses.
Raw usage details are returned in `SolveResult.usage`.

Complete usage requires integer nonnegative `prompt_tokens`, `completion_tokens`,
`prompt_tokens_details.cached_tokens`, and
`completion_tokens_details.reasoning_tokens`. Missing details stop live execution
rather than silently assuming zeros. `cost_usd` is null and `cost_status` unknown
if pricing for either active model or complete usage is missing. Without a USD cap,
complete token usage can still support a token-capped run without known prices.
A USD cap requires both models to have explicit prices before the first call.
Unexpected returned model aliases fail closed; configure exact provider IDs.

Token/request caps span reproducer synthesis, fast and deep calls, and malformed
replies. Transport retries are disabled. Request failures with uncertain billing
stop rather than retry invisibly. A conservative UTF-8 byte-based input reservation
and maximum output size bound admission; this is not an authoritative tokenizer
or a contractual billing reservation at the provider. Actual reported usage is
checked immediately. If a provider exceeds requested limits or reports billing
late, Netron cannot undo the charge. Costs from a provider that lies about usage
cannot be guaranteed by a local client.

## Gauge-hosted orchestration and traces

This checkout implements Gauge in `early_agi.gauge` (not a separately installed
`netron_plastic.gauge` module). `SolveGovernance` instantiates the real GaugeVM and
uses its kernel thermodynamic governor to direct the external guarded solver loop.
It does **not** compile hunk actions into Gauge source/bytecode. Initial localization
is deterministic/read-only; reproducer generation uses fast with one bounded deep
fallback on a malformed reproducer response (diagnostic + reply preview fed back),
and initial patching uses fast.
A failed fast attempt emits RECALL_SINK, restores the ColdSink checkpoint, and
permits SHIFT_COORDINATE/deep escalation. Successful fast steps do not escalate.

Live runs write run-scoped ColdSink events in `.netron/sink.sqlite3`:

```sh
early-agi trace latest --sink .netron/sink.sqlite3 --json
```

The existing trace reader shows probes, execution, rollback, shifts, gate outcomes
and acceptance. Each result includes its `run_id`. Reproducer generation does not
bypass baseline validation or frozen contract hashes. Explicit `--apply` still
checks source drift; dry-run does not change source code, although live runtime
trace/memory databases under `.netron/` are deliberately persistent.

## Candidate reflexes are never trusted rules

Verified `pytest_full` solutions are stored as MeraGraph `solve_candidate` nodes
with `trusted=false`, `candidate=true`, prompt, AST signatures, contract provenance
and hashes, diff hash, cost status and run ID. This is proposal memory, **not**
a compiled trusted ReflexLibrary rule or evidence of generalization. Matching is
conservative: same prompt hash and localized AST signatures. Recall tries exact
hunks in the current sandbox against the current frozen contract. Drift, policy
violations or failed full pytest cause checkpoint rollback and normal live solving.
No historical test result or similarity score can promote a patch on its own.
Generated tests are never replayed as a replacement for the active contract.

All Phase 2 limitations still apply: cooperative Python sandboxing, heuristic
regression localization, per-file rather than cross-file crash atomicity, trusted
custom router code, and task-deadline checks between synchronous operations. An
in-flight HTTP request has its own client timeout, so a task deadline is not a hard
OS resource limit. This implementation does not claim foolproof autonomy, secure
execution of malicious repos, Windows timing improvements, or cheaper future
repairs without measured evidence.
