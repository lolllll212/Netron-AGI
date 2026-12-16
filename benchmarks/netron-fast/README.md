# Netron-Fast Track A slices

`tools/validate_slice_manifests.py` dry-runs every entry in `slices.jsonl`
before any LLM call. Each workspace is a self-contained historical baseline
with a test file from the fixing commit, so the target test must fail on the
baseline and no collection/import error is allowed.

| Slice | Family | Target | Baseline failure |
| --- | --- | --- | --- |
| `conflux-orset-compact` | Conflux | `conflux/crdts.py` | `ORSet.compact` is missing |
| `conflux-validate-f2` | Conflux | `conflux/validate.py` | non-ASCII HMAC and malformed action keys raise `TypeError` |
| `nexus-cheat-filter-smt` | Nexus | `src/nexus/domain/value_objects/cheat_filter.py` | `build_change_certificate` has no `smt_obligations` parameter |
| `nexus-trust-certificate-validators` | Nexus | `src/nexus/domain/value_objects/trust_certificate.py` | `can_commit` compares upper-cased validators against the mixed-case trusted set |

The two families let harvest and promotion demonstrate a strict holdout:
`--holdout-family Nexus` keeps both Nexus slices out of training and exports,
and the held-out evaluation reads them from the same manifest.

Local dry run:

```sh
python tools/validate_slice_manifests.py \
  --manifest benchmarks/netron-fast/slices.jsonl \
  --holdout-family Nexus \
  --workdir tmp-live/slice-validation
```

The validator first loads all four entries with
`include_holdout_tasks=True`, checks that every slice names non-empty
`editable_paths` and `test_targets`, verifies that default loading excludes the
held-out family, and then materializes each workspace into an isolated
temporary directory before running pytest. A slice passes only when pytest
exits with code 1 and the summary shows at least one failed test with no
collection, usage, or internal error.
