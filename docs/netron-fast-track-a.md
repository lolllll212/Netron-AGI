# Track A: Netron-Fast-0.8B data, training, quantization, and promotion gate

This document covers the v0.8 branch workflow. The optional v0.7.1
`dynamic_semantics` diagnostic is complete and **does not** expand V1: triggers
are dominated by whole-module gates and dynamic application code, not pure
stdlib calls, so V1 stays strict and V6 owns dynamic commits.

## 1. Harvest verified telemetry

`tools/harvest_training_data.py` reuses the real solver loop, append-only
canonical message prefixes, `SolveMemory` ColdSink persistence, and
`tools/export_coldsink_dataset.py`.

Sources:

- `fixtures`: `base_pack`, `hard_pack`, `tangled_pack`, and alpha-renamed
  `perturbations`.
- `verify-corpus`: repair tasks generated from
  `benchmarks/verify-corpus/corpus.jsonl` (safe and unsupported protected/cheat
  classes are skipped).
- `real`: manifest-driven Conflux/Nexus bug slices. One or more repo families
  must be named with `--holdout-family`; matching entries are excluded before
  solving and never reach the sink, SFT, or DPO files.

Every selected task is solved by `B = 4..8` siblings (`--siblings`, default
`4`). Volatile pytest wall-clock timings are normalized so the initial
canonical prefix is byte-identical across siblings; the harvester fails closed
if sibling initial prefixes ever diverge. Identical model-step payloads are
deduplicated when merging per-workspace sinks. SFT export keeps only steps from
runs whose verification ended in `ACCEPT`; DPO export pairs accepted and
rejected actions only when both `prefix_sha256` and `messages_json` match
byte-for-byte.

### Local replay smoke (no credentials or network)

```sh
python tools/harvest_training_data.py --router replay \
  --sources fixtures --limit 1 --siblings 4 \
  --workdir tmp-live/harvest-smoke
```

Other sources:

```sh
python tools/harvest_training_data.py --router replay \
  --sources verify-corpus --limit 1 --siblings 4 \
  --workdir tmp-live/harvest-corpus-smoke

python tools/harvest_training_data.py --router replay \
  --sources real --manifest slices.jsonl --holdout-family Nexus \
  --siblings 4 --workdir tmp-live/harvest-real-smoke
```

Replay output is deterministic plumbing validation, not training data.
Outputs under `--workdir` are `sink.sqlite3`, `sft.jsonl`, `dpo.jsonl`, and
`summary.json`. Use `--require-targets` to exit non-zero unless the export
meets the 1,000–2,500 SFT turn and 500–1,000 DPO pair targets.

### Real manifest schema

JSONL (one object per line) or a JSON array. Each entry needs:

| Field | Notes |
| --- | --- |
| `id` | unique task id |
| `repo_family` (or `family`) | compared case-insensitively against `--holdout-family` |
| `prompt` | solver task prompt; naming the target file helps deterministic localization |
| `files` | optional object mapping relative paths to UTF-8 text |
| `workspace` | optional path to a workspace directory, relative to the manifest or absolute |
| `repo_path` + `commit` | optional git repository and commit archive source |
| `subdir` | optional subdirectory for `repo_path` archives (stripped from workspace paths) |
| `candidates` | optional replay candidates; each has `name`, `rationale`, and `edits` (`[{path, content}]` or `{path: content}`) |
| `fix_index` | candidate index used by replay sibling 0 (default `0`) |

Workspace/file inputs are bounded to 4 MB per file, 2,000 files, and 30 MB
total. The held-out repo family must be present in evaluation manifests but is
excluded from harvest tasks and from all exported datasets.

### Live harvest

```sh
python tools/harvest_training_data.py --router openai \
  --sources fixtures verify-corpus real \
  --manifest slices.jsonl --holdout-family Nexus \
  --siblings 4 --require-targets \
  --base-url "$OPENAI_BASE_URL" \
  --fast-model "$FAST_MODEL" --deep-model "$DEEP_MODEL" \
  --api-key-env OPENAI_API_KEY \
  --pricing-file prices.json --max-cost-usd 25 \
  --workdir tmp-live/harvest
```

Explicit pricing maps exact requested model IDs to USD per million tokens
(`input`, `output`, optional `cached_input`). Live runs fail closed on missing
usage details or unpriced cost caps, matching the solver's accounting contract.

## 2. Cloud GPU training (16 GB VRAM)

Run these steps on the cloud GPU host; they were not executed on the local
4 GB laptop.

1. **SFT**: `Qwen/Qwen3.5-0.8B` (or `Qwen/Qwen3-0.6B`), assistant-only loss over
   the final assistant edit turn from `sft.jsonl`, Rank-32 LoRA on attention
   and MLP projections, BF16. Mask all system/user/observation tokens. Keep the
   canonical chat prefix byte-identical to the solver's messages.
2. **DPO**: one epoch over `dpo.jsonl` turn-level pairs continuing the SFT
   adapter, `learning_rate=5e-6`, `beta=0.1`, chosen/rejected serialized with
   the same canonical JSON policy as the solver action schema.
3. **Quantize**: convert the merged model to GGUF and export:
   - `Q8_0` expected artifact size ~650–900 MB (fits 4 GB VRAM with batched KV
     caches);
   - `Q4_K_M` for smaller deployments.
4. Record the untuned base and fine-tuned GGUFs with the same tokenizer,
   generation settings, and GBNF grammar enforcing the solver action schema.

## 3. Promotion gate

Promote Netron-Fast only when **all** of the following hold on the held-out
repo family (never seen during harvest or training):

- held-out assistant edit loss <= 0.80 nats (PPL <= 2.23);
- 0% format rollbacks under the GBNF action grammar;
- 0 false-safes through V0–V6 verification;
- lower wall-clock time-to-PROVED-commit than the untuned base model under the
  same solver budgets.

If any gate fails, keep the untuned base model and record the per-gate metrics
in the track report.
