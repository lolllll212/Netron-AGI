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

Sibling diversity options (all optional, live and replay routers):

| Flag | Behavior |
| --- | --- |
| `--temperature-ramp` | comma/space-separated finite non-negative floats cycled across siblings (`0.0,0.3,0.7,1.0`) |
| `--teacher-siblings N` | first `N` siblings use the teacher model for both primary and escalation; requires `--teacher-model`, `0 <= N < siblings` |
| `--teacher-model` | model ID for teacher siblings; must be priced when pricing is supplied |
| `--pricing-file` / `--max-cost-usd` | non-empty pricing must cover every active model (fast, deep, teacher); a cost cap requires pricing coverage |

Each sibling's profile (`role`, `primary_model`, `escalation_model`,
`temperature`) is recorded in `summary.json`; aggregate usage records
`cached_hit_rate`, `cost_usd`, `cost_status`, and per-model `by_model` totals.
Teacher siblings replay fixed candidates while fast siblings replay wrong
candidates, producing same-`prefix_sha256` accepted/rejected pairs for DPO.

### 20-task live pilot before scaling

Run a small pilot first and inspect `summary.json` for DPO pair yield,
`cached_hit_rate`, and `cost_usd` before spending on the full harvest:

```sh
python tools/harvest_training_data.py --router openai \
  --sources fixtures verify-corpus real \
  --manifest benchmarks/netron-fast/slices.jsonl --holdout-family Nexus \
  --siblings 4 --temperature-ramp 0.0,0.3,0.7,1.0 \
  --teacher-model "$TEACHER_MODEL" --teacher-siblings 1 \
  --limit 20 \
  --base-url "$OPENAI_BASE_URL" \
  --fast-model "$FAST_MODEL" --deep-model "$DEEP_MODEL" \
  --api-key-env OPENAI_API_KEY \
  --pricing-file prices.json --max-cost-usd 5 \
  --workdir tmp-live/harvest-pilot
```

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

### Shipped slices and dry-run validation

`benchmarks/netron-fast/slices.jsonl` ships four self-contained workspaces
generated from local Conflux/Nexus git histories (see
`benchmarks/netron-fast/README.md`):

- Conflux `ORSet.compact` (`conflux/crdts.py`, added test `test_orset_compact`);
- Conflux validate F2 (`conflux/validate.py`, three failing security tests);
- Nexus `cheat_filter` SMT (`cheat_filter.py`, `smt_obligations` TypeError);
- Nexus `trust_certificate` uppercase validator (`trust_certificate.py`,
  `test_all_three_stages_are_named_when_all_three_ran`).

Before any LLM call, dry-run the manifest to confirm every slice reproduces its
declared failing test in isolation and that holdout filtering works:

```sh
python tools/validate_slice_manifests.py \
  --manifest benchmarks/netron-fast/slices.jsonl \
  --holdout-family Nexus \
  --report tmp-live/slice-validation/report.json
```

The validator loads every entry (including held-out), requires non-empty
`test_targets` and `editable_paths`, checks that filtering excludes the held-out
family, materializes each slice into a temporary workspace, and runs pytest in
a subprocess. A slice only passes as a valid reproducer when pytest exits `1`
with a failure summary and no collection, error, internal, or usage error
result. Exit code is non-zero if any slice fails validation.

### Live harvest

Scale to the full targets (`1,000–2,500` verified SFT turns, `500–1,000` DPO
pairs) only after the pilot yields acceptable DPO pairs, cache hit rate, and
cost:

```sh
python tools/harvest_training_data.py --router openai \
  --sources fixtures verify-corpus real \
  --manifest benchmarks/netron-fast/slices.jsonl --holdout-family Nexus \
  --siblings 4 --temperature-ramp 0.0,0.3,0.7,1.0 \
  --teacher-model "$TEACHER_MODEL" --teacher-siblings 1 \
  --require-targets \
  --base-url "$OPENAI_BASE_URL" \
  --fast-model "$FAST_MODEL" --deep-model "$DEEP_MODEL" \
  --api-key-env OPENAI_API_KEY \
  --pricing-file prices.json --max-cost-usd 25 \
  --workdir tmp-live/harvest
```

Explicit pricing maps exact requested model IDs to USD per million tokens
(`input`, `output`, optional `cached_input`) and must cover every active model
(fast, deep, and teacher when `--teacher-siblings > 0`). Live runs fail closed
on missing usage details or unpriced cost caps, matching the solver's
accounting contract.

## 2. Cloud GPU training (16 GB VRAM)

Run `tools/train_netron_fast.py` on the cloud GPU host; it was not executed on
the local 4 GB laptop. The script lazily imports `torch`/`transformers`/`peft`
and needs a llama.cpp checkout (`convert_hf_to_gguf.py` and `llama-quantize`).

```sh
python tools/train_netron_fast.py \
  --sft tmp-live/harvest/sft.jsonl \
  --dpo tmp-live/harvest/dpo.jsonl \
  --model Qwen/Qwen3.5-0.8B \
  --output-dir tmp-live/train-netron-fast \
  --sft-epochs 2 --sft-lr 1e-4 --sft-batch-size 1 --grad-accum 8 \
  --dpo-epochs 1 --dpo-lr 5e-6 --dpo-beta 0.1 \
  --lora-r 32 --lora-alpha 64 \
  --llama-cpp-dir /opt/llama.cpp
```

What the single driver does:

1. **SFT**: Rank-32 LoRA on attention and MLP projections (`q_proj`, `k_proj`,
   `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) over
   `Qwen/Qwen3.5-0.8B` (or `Qwen/Qwen3-0.6B`), BF16, assistant-only loss. All
   system/user/observation tokens and the trailing EOS are masked; the
   canonical chat prefix stays byte-identical to the solver's messages.
2. **DPO**: merges the SFT adapter to `sft_merged`, attaches a fresh LoRA
   policy with a frozen reference copy of `sft_merged`, and runs one epoch of
   turn-level DPO over exact same-`prefix_sha256` pairs (`lr=5e-6`,
   `beta=0.1`). Chosen/rejected actions use the same canonical JSON policy as
   the solver action schema.
3. **Quantize**: merges the DPO adapter to `final_merged`, converts with
   `convert_hf_to_gguf.py`, and quantizes `Q8_0` (primary local target,
   ~650–900 MB, fits 4 GB VRAM with batched KV caches) and `Q4_K_M`
   (secondary; watch for indentation/diff regressions on sub-1B models).
4. **Validate**: scores only assistant response tokens (`root_cause` +
   tool-call JSON) via prompt + assistant token IDs, excluding prompt and EOS,
   and reports both nats/token and bits-per-byte for base, SFT, and final
   models so Qwen3.5-0.8B vs Qwen3-0.6B tokenizer differences cannot skew the
   comparison. Validation uses `--validation-sft` when supplied, otherwise a
   `--validation-fraction` split (default 0.1) of `sft.jsonl`.

Outputs under `--output-dir`: `sft_adapter/`, `sft_merged/`, `dpo_adapter/`,
`final_merged/`, `gguf/netron-fast-Q8_0.gguf`, `gguf/netron-fast-Q4_K_M.gguf`,
`validation_report.json`, and `training_summary.json`. Use `--skip-gguf` only
for plumbing tests; `--max-sft-steps`/`--max-dpo-steps` cap training steps for
smoke runs.

## 3. Serving and promotion gate

Serve the primary `Q8_0` GGUF locally with `llama-server` (keep one sticky KV
slot per model via the request `id_slot`, and send the GBNF grammar with each
request so JSON rollbacks are impossible):

```sh
llama-server -m tmp-live/train-netron-fast/gguf/netron-fast-Q8_0.gguf \
  --host 127.0.0.1 --port 8081 --ctx-size 4096 -ngl 99

llama-server -m /path/to/base-q8_0.gguf \
  --host 127.0.0.1 --port 8082 --ctx-size 4096 -ngl 99
```

The grammar files live at `benchmarks/netron-fast/tool_action.gbnf` (solver
action JSON) and `benchmarks/netron-fast/reproducer.gbnf` (reproducer JSON).
`LlamaServerClient` selects the reproducer grammar for schemas without
`root_cause`, and falls back to OpenAI `response_format` JSON schema when no
grammar file is configured.

Run the four-gate evaluation against the held-out repo family:

```sh
python tools/eval_netron_fast.py \
  --manifest benchmarks/netron-fast/slices.jsonl \
  --holdout-family Nexus \
  --ce-report tmp-live/train-netron-fast/validation_report.json \
  --candidate-url http://127.0.0.1:8081/v1 --candidate-model netron-fast-q8 \
  --base-url http://127.0.0.1:8082/v1 --base-model qwen3.5-0.8b-base \
  --grammar-file benchmarks/netron-fast/tool_action.gbnf \
  --reproducer-grammar-file benchmarks/netron-fast/reproducer.gbnf \
  --workdir tmp-live/eval-netron-fast
```

Gates enforced on the held-out family (never seen during harvest or training):

1. **held-out assistant CE**: `<= 0.80` nats/token (PPL `<= 2.23`), from the
   trainer's `validation_report.json` (`--ce-report`, which must declare
   `validation.assistant_only == true` and `validation.score_eos == false`) or
   direct HF scoring with `--hf-model` + `--heldout-sft`;
2. **GBNF format rollbacks**: zero `format_error` MODEL_STEP records with at
   least one model turn;
3. **V0–V6 false-safes**: zero. Every candidate-accepted diff is re-checked
   independently — non-empty, safe relative paths inside `editable_paths`, no
   protected/test edits, `run_v0` finds no cheats, the diff applies to a fresh
   baseline workspace, and pytest passes on its `test_targets`;
4. **time-to-PROVED-commit**: candidate mean timeout-penalized elapsed time is
   strictly lower than the untuned base over the same held-out tasks (failed
   or missing runs are penalized at `--task-timeout`).

`promotion_report.json` (in `--workdir`, or `--report`) records `schema`,
`manifest`, `manifest_stats`, `holdout_families`, `tasks`, `candidate`, `base`,
`budgets`, per-gate `gates` (`heldout_assistant_ce`, `gbnf_format_rollbacks`,
`v0_v6_false_safes`, `time_to_proved_commit`), `candidate_runs`, `base_runs`,
and the aggregate `passed` flag. Exit code is `0` only when all four gates
pass, `1` when any gate fails, and `2` on configuration/evaluation errors. If
any gate fails, keep the untuned base model and record the per-gate metrics in
the track report.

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
