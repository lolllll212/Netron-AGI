# Phase 2: offline scripted repository solver

This is an offline-first repair framework, not a live autonomous agent or an
independent correctness oracle. No provider client, paid call, dual-tier model,
or reflex learning is wired in this phase. Phase 1 pytest/sandbox semantics stay
unchanged. Localization uses prompt words, symbols and import centrality, not
fixture IDs. Related tests are selected lexically from discovered test files;
this heuristic can miss regressions, so review targets and run your project's
complete test suite independently before release.

## CLI

```sh
early-agi solve --repo /path/to/repo "fix pricing total" --script repair.json --dry-run --json
early-agi solve --repo /path/to/repo "fix pricing total" --script repair.json --apply
```

A script is explicit deterministic input (no generation happens on its own):

```json
{
  "responses": [
    {"tokens": 0, "actions": [{"tool": "read_lines", "arguments": {"path": "pricing.py", "start": 1, "end": 80}}]},
    {"tokens": 0, "done": true, "actions": [{"tool": "apply_hunk", "arguments": {
      "path": "pricing.py", "search_block": "return sum(items) + 1", "replace_block": "return sum(items)"
    }}]}
  ]
}
```

Each response permits one bounded action. Tools are `read_lines`, literal
`search_repo`, `apply_hunk` (one exact occurrence, Python syntax checked), and
`run_verification`. `--max-attempts`, `--max-steps`, `--max-tokens` and
`--max-requests` bound the loop. A custom offline router implements
`next(context, max_tokens)`; declared tokens are accounted without implying real
provider billing. `cost_usd` stays null/unknown; no pricing is fabricated.
The script's `tokens` declaration is trusted offline telemetry, not metering of
arbitrary Python computation inside a custom router.

## Acceptance and rollback

Existing failing tests must fail under pytest. If selected baseline tests pass
or none exist, provide an optional script `reproducer` object containing `path`
(a new `tests/test_*.py` file) and `content`. It must fail independently on baseline;
syntax/import/collection errors are rejected. A generated reproducer is explicitly
labeled `generated_reproducer`, never an independent oracle. Existing contracts
are labeled `existing_test`. All acceptance/regression test bytes are hashed and
frozen before requesting any patch. Baseline execution may not mutate the repo.

Attempts use file-backed temporary ColdSink WAL checkpoints and full sandbox
restore on failure. Receipts are session-local and removed after completion;
this phase does not claim persistent learned memory. Every candidate must pass
`pytest_full` across frozen acceptance plus localized regression targets. Direct
smokes cannot promote a patch. This is a bounded scripted tool loop, not a claim
that Gauge or a live dual-tier model is governing it. Phase 3 integration remains
separate.

Dry-run leaves source files untouched. Apply checks the complete governed source
snapshot under the cooperative workspace lock, stages individual replacements
in sibling temporary files and restores the source snapshot on application I/O
failure. File replacements are atomic individually, **not** a cross-file atomic
transaction against arbitrary noncooperating editors or process crashes. Source
drift detected before applying aborts without overwriting it. Generated acceptance
tests are included in the reviewed diff and applied with the successful repair.

## Security and limits

Tools deny traversal, symlinks, credentials, environment files, lockfiles, runtime
state and Git internals. Only localized editable files may receive hunks;
pre-existing tests are protected and frozen tests cannot be allowlisted away.
Tools cap line windows, search output, diff lines and step counts. Pytest gets a
per-call timeout; a task deadline is checked between synchronous operations and
caps final verification. A custom router is trusted Python and cannot be forcibly
cancelled mid-call by this API. There is no monetary-budget enforcement without
pricing and reliable external usage data.

Tests execute arbitrary repository Python in cooperative worker processes, not a
hostile-code OS sandbox. Reproducers must be reviewed as code before execution.
Path policy on tools does not stop malicious test code from reading files or
using the network. Offline here means the solver makes zero model/network calls;
it does not turn untrusted pytest code into a network-isolated environment.

`early-agi bench` and `early-agi trace` dispatch to existing entrypoints; dedicated
`early-agi-bench`, `early-agi-gauge` and MCP entrypoints remain unchanged.
