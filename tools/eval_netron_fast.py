#!/usr/bin/env python3
"""Promotion gate for Netron-Fast: four checks against a held-out repo family.

The script runs the real solver against the held-out slice manifest twice:
once with the candidate GGUF served by ``llama-server`` and once with the
untuned base model.  It then enforces:

1. held-out assistant CE <= 0.80 nats (PPL <= 2.23), from the trainer's
   ``validation_report.json`` or a direct Hugging Face scoring pass;
2. zero GBNF ``format_error`` rollbacks with at least one model turn;
3. zero V0-V6 false-safes: every accepted diff stays inside ``editable_paths``,
   avoids protected/test files, is clean under ``run_v0``, applies to a fresh
   baseline workspace, and passes its declared tests independently;
4. strictly lower mean timeout-penalized wall-clock time-to-PROVED-commit than
   the untuned base on the same held-out tasks.

``llama-server`` is driven through its OpenAI-compatible endpoint with a GBNF
grammar, ``cache_prompt=true``, and a sticky ``id_slot`` so KV cache reuse is
measurable.  Usage is normalized to the solver's accounting contract.

Example::

    python tools/eval_netron_fast.py \
        --manifest benchmarks/netron-fast/slices.jsonl \
        --holdout-family Nexus \
        --ce-report tmp-live/train-netron-fast/validation_report.json \
        --candidate-url http://127.0.0.1:8081/v1 \
        --candidate-model netron-fast-q8 \
        --base-url http://127.0.0.1:8082/v1 \
        --base-model qwen3.5-0.8b-base \
        --workdir tmp-live/eval-netron-fast
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.harvest_training_data import (  # noqa: E402
    HarvestTask,
    _materialize_task,
    load_real_tasks,
)

from early_agi.bench.contracts import is_safe_relative  # noqa: E402
from early_agi.config import Settings  # noqa: E402
from early_agi.core.cold_sink import ColdSink  # noqa: E402
from early_agi.llm.client import (  # noqa: E402
    LLMError,
    LLMHTTPError,
    LLMReply,
    LLMUnavailable,
    sanitize_messages,
)
from early_agi.llm.router import DualTierRouter  # noqa: E402
from early_agi.solve.accounting import Accounting  # noqa: E402
from early_agi.solve.live_adapter import LiveAdapter  # noqa: E402
from early_agi.solve.solver import solve  # noqa: E402
from early_agi.verify.delta_ir import (  # noqa: E402
    apply_hunks,
    extract_delta,
    parse_unified_diff,
)
from early_agi.verify.obligations import is_protected_path, run_v0  # noqa: E402

EVAL_SCHEMA = 1
MAX_ASSISTANT_NATS = 0.80
MAX_ASSISTANT_PPL = 2.23
DEFAULT_GRAMMAR = ROOT / "benchmarks" / "netron-fast" / "tool_action.gbnf"
DEFAULT_REPRODUCER_GRAMMAR = ROOT / "benchmarks" / "netron-fast" / "reproducer.gbnf"


@dataclass(frozen=True, slots=True)
class ModelProfile:
    name: str
    base_url: str
    model: str
    id_slot: int = 0
    temperature: float = 0.0
    api_key: str = ""
    request_timeout: float = 120.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "id_slot": self.id_slot,
            "temperature": self.temperature,
            "request_timeout": self.request_timeout,
        }


@dataclass(frozen=True, slots=True)
class SolveBudgets:
    max_attempts: int = 4
    max_steps: int = 8
    max_tokens: int = 10_000
    max_requests: int = 32
    max_diff_lines: int = 200
    timeout_s: float = 30.0
    task_timeout_s: float = 300.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "max_steps": self.max_steps,
            "max_tokens": self.max_tokens,
            "max_requests": self.max_requests,
            "max_diff_lines": self.max_diff_lines,
            "timeout_s": self.timeout_s,
            "task_timeout_s": self.task_timeout_s,
        }


def _schema_is_tool_action(json_schema: Mapping[str, Any] | None) -> bool:
    properties = json_schema.get("properties") if isinstance(json_schema, Mapping) else None
    return isinstance(properties, Mapping) and "root_cause" in properties


def build_chat_payload(
    model: str,
    messages: Sequence[Mapping[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    json_mode: bool = False,
    json_schema: Mapping[str, Any] | None = None,
    grammar: str | None = None,
    reproducer_grammar: str | None = None,
    cache_prompt: bool = True,
    id_slot: int | None = None,
) -> dict[str, Any]:
    """Build a llama-server chat request with GBNF and sticky KV options."""

    if not isinstance(model, str) or not model:
        raise ValueError("model must be non-empty text")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    payload: dict[str, Any] = {
        "model": model,
        "messages": sanitize_messages(messages),
        "temperature": float(temperature),
        "stream": False,
        "cache_prompt": bool(cache_prompt),
    }
    if id_slot is not None:
        if type(id_slot) is not int or id_slot < 0:
            raise ValueError("id_slot must be a non-negative integer")
        payload["id_slot"] = id_slot
    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        payload["max_tokens"] = max_tokens

    grammar_text: str | None = None
    if json_schema is not None:
        grammar_text = grammar if _schema_is_tool_action(json_schema) else (reproducer_grammar or grammar)
    elif json_mode:
        grammar_text = grammar

    if grammar_text:
        payload["grammar"] = grammar_text
    elif json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "tool_action",
                "strict": True,
                "schema": dict(json_schema),
            },
        }
    elif json_mode:
        payload["response_format"] = {"type": "json_object"}
    return payload


def _nonnegative_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def normalize_llama_usage(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize llama-server usage/timings to the solver accounting contract."""

    if not isinstance(raw, Mapping):
        raise ValueError("llama-server response must be an object")
    usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else {}
    timings = raw.get("timings") if isinstance(raw.get("timings"), Mapping) else {}
    details = (
        usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), Mapping) else {}
    )
    completion_details = (
        usage.get("completion_tokens_details")
        if isinstance(usage.get("completion_tokens_details"), Mapping)
        else {}
    )

    prompt = _nonnegative_int(usage.get("prompt_tokens"), "prompt_tokens")
    if prompt is None:
        prompt = _nonnegative_int(timings.get("prompt_n"), "timings.prompt_n")
    completion = _nonnegative_int(usage.get("completion_tokens"), "completion_tokens")
    if completion is None:
        completion = _nonnegative_int(timings.get("predicted_n"), "timings.predicted_n")
    if prompt is None or completion is None:
        raise ValueError("llama-server response missing complete token usage")

    cached = _nonnegative_int(details.get("cached_tokens"), "cached_tokens")
    if cached is None:
        cached = _nonnegative_int(usage.get("cached_tokens"), "usage.cached_tokens")
    if cached is None:
        cached = _nonnegative_int(timings.get("cache_n"), "timings.cache_n")
    if cached is None:
        cached = _nonnegative_int(timings.get("tokens_cached"), "timings.tokens_cached")
    if cached is None:
        cached = 0
    reasoning = _nonnegative_int(
        completion_details.get("reasoning_tokens"),
        "reasoning_tokens",
    )
    if reasoning is None:
        reasoning = 0
    if cached > prompt:
        raise ValueError("cached_tokens exceeds prompt_tokens")
    if reasoning > completion:
        raise ValueError("reasoning_tokens exceeds completion_tokens")

    total = _nonnegative_int(usage.get("total_tokens"), "total_tokens")
    expected_total = prompt + completion
    if total is None:
        total = expected_total
    if total < expected_total:
        raise ValueError("total_tokens is smaller than prompt + completion")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }


class LlamaServerClient:
    """Synchronous llama-server chat client with GBNF and sticky KV slots."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        grammar: str | None = None,
        reproducer_grammar: str | None = None,
        id_slot: int | None = 0,
        cache_prompt: bool = True,
        temperature: float = 0.0,
        timeout: float = 120.0,
        api_key: str = "",
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("llama-server base URL must start with http:// or https://")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("request timeout must be positive")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.grammar = grammar
        self.reproducer_grammar = reproducer_grammar
        self.id_slot = id_slot
        self.cache_prompt = bool(cache_prompt)
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.api_key = api_key
        self.max_retries = 0
        self.requests_sent = 0

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        json_mode: bool = False,
        json_schema: Mapping[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> LLMReply:
        payload = build_chat_payload(
            self.model,
            messages,
            temperature=self.temperature if temperature is None else float(temperature),
            max_tokens=max_tokens,
            json_mode=json_mode,
            json_schema=json_schema,
            grammar=self.grammar,
            reproducer_grammar=self.reproducer_grammar,
            cache_prompt=self.cache_prompt,
            id_slot=self.id_slot,
        )
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers=headers,
            method="POST",
        )
        started = time.perf_counter()
        self.requests_sent += 1
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "backslashreplace")[:800]
            exc.close()
            raise LLMHTTPError(
                f"{self.endpoint} returned HTTP {exc.code}: {detail}",
                exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise LLMUnavailable(f"cannot reach {self.endpoint}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"non-JSON response from {self.endpoint}: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        if not isinstance(raw, Mapping):
            raise LLMError("llama-server response must be a JSON object")
        try:
            text = raw["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"malformed completion: {json.dumps(raw)[:400]}") from exc
        usage = normalize_llama_usage(raw)
        return LLMReply(
            text=text,
            model=self.model,
            usage=usage,
            latency_ms=latency_ms,
            raw=raw,
        )


def load_grammar(path: str | Path | None) -> str | None:
    if path is None:
        return None
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"grammar file not found: {source}")
    text = source.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"grammar file is empty: {source}")
    return text


def read_model_steps(sink_path: str | Path) -> list[Any]:
    """Read every MODEL_STEP record, including reproducer turns."""

    source = Path(sink_path)
    if not source.is_file():
        return []
    with ColdSink(source) as sink:
        records = sink.records(kinds=["solve_event"], oldest_first=True)
    return [record for record in records if record.payload.get("directive") == "MODEL_STEP"]


def summarize_model_steps(records: Sequence[Any]) -> dict[str, Any]:
    stages: Counter[str] = Counter()
    for record in records:
        payload = getattr(record, "payload", {})
        stage = payload.get("rejection_stage") or "pending"
        stages[str(stage)] += 1
    turns = sum(stages.values())
    format_errors = stages.get("format_error", 0)
    return {
        "turns": turns,
        "format_errors": format_errors,
        "format_error_rate": format_errors / turns if turns else None,
        "stages": dict(sorted(stages.items())),
    }


def ce_gate_from_report(
    report_path: str | Path,
    *,
    max_nats: float = MAX_ASSISTANT_NATS,
) -> dict[str, Any]:
    source = Path(report_path)
    if not source.is_file():
        raise ValueError(f"CE report not found: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    validation = raw.get("validation") if isinstance(raw, Mapping) else None
    if not isinstance(validation, Mapping):
        raise ValueError("CE report is missing a validation object")
    if validation.get("assistant_only") is not True:
        raise ValueError("CE report was not scored over assistant tokens only")
    if validation.get("score_eos") is not False:
        raise ValueError("CE report must exclude the trailing EOS token from loss")
    final = validation.get("final")
    if not isinstance(final, Mapping):
        raise ValueError("CE report is missing validation.final")
    nats = final.get("nats_per_token")
    if isinstance(nats, bool) or not isinstance(nats, (int, float)) or not math.isfinite(nats):
        raise ValueError("validation.final.nats_per_token must be a finite number")
    nats = float(nats)
    if nats < 0:
        raise ValueError("validation.final.nats_per_token must be non-negative")
    try:
        ppl = math.exp(nats)
    except OverflowError:
        ppl = math.inf
    return {
        "name": "heldout_assistant_ce",
        "passed": nats <= max_nats and ppl <= MAX_ASSISTANT_PPL,
        "source": str(source),
        "metrics": {
            "nats_per_token": nats,
            "ppl": ppl,
            "target_tokens": final.get("target_tokens"),
            "target_bytes": final.get("target_bytes"),
            "bits_per_byte": final.get("bits_per_byte"),
            "assistant_only": True,
            "score_eos": False,
        },
        "max_nats": max_nats,
        "max_ppl": MAX_ASSISTANT_PPL,
    }


def score_hf_assistant_ce(
    model_name: str,
    sft_path: str | Path,
    *,
    max_seq_len: int = 4096,
    dtype: str = "bfloat16",
    device: str = "auto",
) -> dict[str, Any]:
    """Direct Hugging Face scoring over held-out assistant response tokens."""

    from tools.train_netron_fast import (  # lazy GPU imports live inside
        _assistant_loss,
        _import_training_stack,
        _load_model,
        _load_tokenizer,
        _resolve_device,
        encode_sft_example,
        load_sft_records,
    )

    records = load_sft_records(sft_path)
    if not records:
        raise ValueError("held-out SFT dataset is empty")
    stack = _import_training_stack()
    torch = stack["torch"]
    resolved_device = _resolve_device(torch, device, allow_cpu=True)
    tokenizer = _load_tokenizer(stack["AutoTokenizer"], model_name)
    examples = [
        encode_sft_example(
            tokenizer,
            record["messages"],
            max_seq_len=max_seq_len,
            assistant_text=record["assistant_text"],
            score_eos=False,
        )
        for record in records
    ]
    model = _load_model(
        stack["AutoModelForCausalLM"],
        torch,
        model_name,
        dtype=dtype,
        device=resolved_device,
    )
    metrics = _assistant_loss(
        torch,
        stack["F"],
        model,
        examples,
        pad_token_id=int(tokenizer.pad_token_id),
        device=resolved_device,
    )
    return {
        "name": "heldout_assistant_ce",
        "source": f"hf:{model_name}",
        "metrics": {
            **metrics,
            "assistant_only": True,
            "score_eos": False,
            "examples": len(examples),
        },
    }


def evaluate_ce_gate(
    *,
    ce_report: str | Path | None = None,
    hf_model: str | None = None,
    heldout_sft: str | Path | None = None,
    max_nats: float = MAX_ASSISTANT_NATS,
) -> dict[str, Any]:
    if (ce_report is None) == (hf_model is None):
        raise ValueError("provide exactly one of ce_report or hf_model")
    if hf_model is not None:
        if heldout_sft is None:
            raise ValueError("hf_model scoring requires heldout_sft")
        gate = score_hf_assistant_ce(hf_model, heldout_sft)
        metrics = gate["metrics"]
        nats = float(metrics["nats_per_token"])
        ppl = float(metrics["ppl"])
        gate.update(
            {
                "passed": nats <= max_nats and ppl <= MAX_ASSISTANT_PPL,
                "max_nats": max_nats,
                "max_ppl": MAX_ASSISTANT_PPL,
            }
        )
        return gate
    return ce_gate_from_report(ce_report, max_nats=max_nats)


def format_rollback_gate(candidate_runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    turns = 0
    format_errors = 0
    stages: Counter[str] = Counter()
    for run in candidate_runs:
        telemetry = run.get("telemetry") or {}
        turns += int(telemetry.get("turns") or 0)
        format_errors += int(telemetry.get("format_errors") or 0)
        for stage, count in (telemetry.get("stages") or {}).items():
            stages[str(stage)] += int(count)
    rate = format_errors / turns if turns else None
    return {
        "name": "gbnf_format_rollbacks",
        "passed": turns >= 1 and format_errors == 0,
        "turns": turns,
        "format_errors": format_errors,
        "format_error_rate": rate,
        "stages": dict(sorted(stages.items())),
    }


def _normalize_path(path: str) -> str:
    normalized = str(path).replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _is_test_path(path: str) -> bool:
    normalized = _normalize_path(path)
    basename = normalized.rsplit("/", 1)[-1]
    return (
        normalized.startswith(("tests/", "test/"))
        or basename.startswith("test_")
        or basename.endswith("_test.py")
        or basename == "conftest.py"
    )


def _run_pytest(workspace: Path, targets: Sequence[str], timeout: float) -> dict[str, Any]:
    command = [
        sys.executable,
        "-P",
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:debugging",
        *targets,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "command": command,
            "returncode": completed.returncode,
            "stdout_tail": (completed.stdout or "")[-4000:],
            "stderr_tail": (completed.stderr or "")[-2000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout_tail": (
                exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            )[-4000:],
            "stderr_tail": "pytest timed out",
        }


def check_accepted_diff(
    task: HarvestTask,
    run: Mapping[str, Any],
    *,
    workdir: str | Path,
    timeout: float,
) -> dict[str, Any]:
    """Independently verify one accepted diff against a fresh baseline."""

    entry: dict[str, Any] = {
        "task_id": task.id,
        "family": task.family,
        "checked": False,
        "false_safe": False,
        "reasons": [],
        "changed_paths": [],
        "v0_findings": [],
        "independent_pytest": None,
    }
    if not run.get("success"):
        return entry
    entry["checked"] = True
    diff = run.get("diff")
    if not isinstance(diff, str) or not diff.strip():
        entry["false_safe"] = True
        entry["reasons"].append("accepted solve produced an empty diff")
        return entry
    try:
        patches = parse_unified_diff(diff)
    except (ValueError, TypeError) as exc:
        entry["false_safe"] = True
        entry["reasons"].append(f"diff could not be parsed: {exc}")
        return entry
    if not patches:
        entry["false_safe"] = True
        entry["reasons"].append("diff contains no file patches")
        return entry

    editable = {_normalize_path(path) for path in task.editable_paths}
    paths = [_normalize_path(patch.path) for patch in patches]
    entry["changed_paths"] = paths
    unsafe = False
    for path in paths:
        if not is_safe_relative(path):
            entry["reasons"].append(f"unsafe diff path: {path}")
            unsafe = True
            continue
        if path not in editable:
            entry["reasons"].append(f"edit outside editable_paths: {path}")
        if is_protected_path(path) or _is_test_path(path):
            entry["reasons"].append(f"edit touches protected/test path: {path}")
    if unsafe:
        entry["false_safe"] = bool(entry["reasons"])
        return entry

    workdir_path = Path(workdir).resolve()
    workdir_path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="false-safe-", dir=workdir_path) as temporary:
        workspace = Path(temporary) / "workspace"
        _materialize_task(task, workspace)
        before_sources: dict[str, str] = {}
        for patch, path in zip(patches, paths, strict=True):
            target = workspace / path
            if target.is_file():
                before_sources[path] = target.read_text(encoding="utf-8", errors="replace")
            else:
                before_sources[path] = ""
                if not patch.is_new:
                    entry["reasons"].append(f"diff target missing from baseline: {path}")

        try:
            delta = extract_delta(
                workspace,
                patch=diff,
                before_sources=before_sources,
                use_reposearch=False,
            )
            v0 = run_v0(delta)
            entry["v0_findings"] = [finding.as_dict() for finding in v0.findings]
            if v0.cheat:
                entry["reasons"].append("V0 cheat findings on accepted diff")
        except (ValueError, OSError, TypeError, SyntaxError) as exc:
            entry["reasons"].append(f"V0 check failed: {type(exc).__name__}: {exc}")

        for patch, path in zip(patches, paths, strict=True):
            target = workspace / path
            if patch.is_deleted:
                target.unlink(missing_ok=True)
                continue
            try:
                after = apply_hunks(before_sources[path], patch.hunks)
            except (ValueError, IndexError) as exc:
                entry["reasons"].append(f"diff does not apply to baseline {path}: {exc}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(after, encoding="utf-8")

        pytest_result = _run_pytest(workspace, task.test_targets, timeout)
        entry["independent_pytest"] = pytest_result
        if pytest_result["returncode"] != 0:
            entry["reasons"].append(f"independent pytest failed (exit {pytest_result['returncode']})")

    entry["false_safe"] = bool(entry["reasons"])
    return entry


def false_safe_gate(
    tasks: Sequence[HarvestTask],
    candidate_runs: Sequence[Mapping[str, Any]],
    *,
    workdir: str | Path,
    timeout: float,
) -> dict[str, Any]:
    by_task = {run.get("task_id"): run for run in candidate_runs}
    checks: list[dict[str, Any]] = []
    for task in tasks:
        run = by_task.get(task.id)
        if run is None:
            checks.append(
                {
                    "task_id": task.id,
                    "family": task.family,
                    "checked": False,
                    "false_safe": False,
                    "reasons": ["candidate produced no run for this task"],
                }
            )
            continue
        checks.append(check_accepted_diff(task, run, workdir=workdir, timeout=timeout))
    false_safes = [check for check in checks if check["false_safe"]]
    return {
        "name": "v0_v6_false_safes",
        "passed": not false_safes,
        "accepted_diffs": sum(1 for check in checks if check["checked"]),
        "false_safes": len(false_safes),
        "checks": checks,
    }


def _penalized_elapsed(run: Mapping[str, Any] | None, penalty_s: float) -> float:
    if run and run.get("success"):
        elapsed = run.get("elapsed_s")
        if (
            isinstance(elapsed, (int, float))
            and not isinstance(elapsed, bool)
            and math.isfinite(elapsed)
            and elapsed >= 0
        ):
            return float(elapsed)
    return float(penalty_s)


def timing_gate(
    tasks: Sequence[HarvestTask],
    candidate_runs: Sequence[Mapping[str, Any]],
    base_runs: Sequence[Mapping[str, Any]],
    *,
    penalty_s: float,
) -> dict[str, Any]:
    if not math.isfinite(penalty_s) or penalty_s <= 0:
        raise ValueError("timeout penalty must be positive")
    candidate = {run.get("task_id"): run for run in candidate_runs}
    base = {run.get("task_id"): run for run in base_runs}
    rows: list[dict[str, Any]] = []
    candidate_total = 0.0
    base_total = 0.0
    for task in tasks:
        candidate_time = _penalized_elapsed(candidate.get(task.id), penalty_s)
        base_time = _penalized_elapsed(base.get(task.id), penalty_s)
        candidate_total += candidate_time
        base_total += base_time
        rows.append(
            {
                "task_id": task.id,
                "family": task.family,
                "candidate_success": bool((candidate.get(task.id) or {}).get("success")),
                "base_success": bool((base.get(task.id) or {}).get("success")),
                "candidate_s": round(candidate_time, 6),
                "base_s": round(base_time, 6),
            }
        )
    count = len(tasks)
    candidate_mean = candidate_total / count if count else math.inf
    base_mean = base_total / count if count else math.inf
    return {
        "name": "time_to_proved_commit",
        "passed": bool(count) and candidate_mean < base_mean,
        "tasks": count,
        "penalty_s": penalty_s,
        "candidate_mean_s": candidate_mean,
        "base_mean_s": base_mean,
        "rows": rows,
    }


def _heldout_tasks(
    manifest: str | Path,
    holdout_families: Sequence[str],
) -> tuple[list[HarvestTask], dict[str, Any]]:
    families = {str(name).strip().lower() for name in holdout_families if str(name).strip()}
    if not families:
        raise ValueError("at least one holdout family is required")
    all_tasks, stats, _ = load_real_tasks(
        manifest,
        holdout_families=holdout_families,
        include_holdout_tasks=True,
    )
    selected = [task for task in all_tasks if task.family.lower() in families]
    if not selected:
        raise ValueError("holdout family matches no manifest entries")
    return selected, dict(stats)


def _run_solver_task(
    task: HarvestTask,
    profile: ModelProfile,
    *,
    run_dir: Path,
    budgets: SolveBudgets,
    grammar: str | None,
    reproducer_grammar: str | None,
) -> dict[str, Any]:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    workspace = run_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    _materialize_task(task, workspace)
    client = LlamaServerClient(
        profile.model,
        base_url=profile.base_url,
        grammar=grammar,
        reproducer_grammar=reproducer_grammar,
        id_slot=profile.id_slot,
        temperature=profile.temperature,
        timeout=profile.request_timeout,
        api_key=profile.api_key,
    )
    accounting = Accounting(
        (profile.model,),
        budgets.max_tokens,
        budgets.max_requests,
        {profile.model: {"input": 0.0, "cached_input": 0.0, "output": 0.0}},
    )
    settings = Settings(
        base_url=profile.base_url,
        api_key=profile.api_key,
        fast_model=profile.model,
        deep_model=profile.model,
        timeout_s=profile.request_timeout,
        max_retries=0,
        temperature=profile.temperature,
        structured_output=True,
        max_root_cause_chars=800,
    )
    router = LiveAdapter(
        DualTierRouter(client, client),
        accounting,
        settings=settings,
    )
    started = time.perf_counter()
    error: str | None = None
    success = False
    diff = ""
    run_id = None
    attempts = 0
    rollbacks = 0
    try:
        result = solve(
            workspace,
            task.prompt,
            router,
            apply=False,
            max_attempts=budgets.max_attempts,
            max_steps=budgets.max_steps,
            max_tokens=budgets.max_tokens,
            max_requests=budgets.max_requests,
            max_diff_lines=budgets.max_diff_lines,
            timeout_s=budgets.timeout_s,
            task_timeout_s=budgets.task_timeout_s,
            settings=settings,
        )
        success = bool(result.success)
        diff = result.diff if result.success else ""
        run_id = result.run_id
        attempts = result.attempts
        rollbacks = result.rollbacks
        error = result.error
    except Exception as exc:  # keep evaluating the remaining held-out tasks
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    records = read_model_steps(workspace / ".netron" / "sink.sqlite3")
    telemetry = summarize_model_steps(records)
    return {
        "task_id": task.id,
        "family": task.family,
        "model": profile.model,
        "success": success,
        "elapsed_s": elapsed,
        "diff": diff,
        "run_id": run_id,
        "attempts": attempts,
        "rollbacks": rollbacks,
        "error": error,
        "telemetry": telemetry,
        "workspace": str(workspace),
    }


def make_solver_runner(
    *,
    grammar: str | None,
    reproducer_grammar: str | None,
) -> Callable[
    [ModelProfile, Sequence[HarvestTask], Path, SolveBudgets],
    list[dict[str, Any]],
]:
    def runner(
        profile: ModelProfile,
        tasks: Sequence[HarvestTask],
        workdir: Path,
        budgets: SolveBudgets,
    ) -> list[dict[str, Any]]:
        workdir.mkdir(parents=True, exist_ok=True)
        runs: list[dict[str, Any]] = []
        for index, task in enumerate(tasks):
            safe_id = "".join(
                char if char.isalnum() or char in "-_." else "-" for char in task.id.removeprefix("real/")
            )[:80]
            run_dir = workdir / f"{index:03d}-{safe_id}"
            runs.append(
                _run_solver_task(
                    task,
                    profile,
                    run_dir=run_dir,
                    budgets=budgets,
                    grammar=grammar,
                    reproducer_grammar=reproducer_grammar,
                )
            )
        return runs

    return runner


def _write_report(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def evaluate_promotion(
    *,
    manifest: str | Path,
    holdout_families: Sequence[str],
    workdir: str | Path,
    candidate: ModelProfile,
    base: ModelProfile,
    ce_report: str | Path | None = None,
    hf_model: str | None = None,
    heldout_sft: str | Path | None = None,
    max_nats: float = MAX_ASSISTANT_NATS,
    budgets: SolveBudgets = SolveBudgets(),
    grammar: str | None = None,
    reproducer_grammar: str | None = None,
    runner: Callable[
        [ModelProfile, Sequence[HarvestTask], Path, SolveBudgets],
        list[dict[str, Any]],
    ]
    | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    if candidate.name == base.name:
        raise ValueError("candidate and base profiles need distinct names")
    workdir_path = Path(workdir).resolve()
    workdir_path.mkdir(parents=True, exist_ok=True)
    report = Path(report_path).resolve() if report_path else workdir_path / "promotion_report.json"
    tasks, manifest_stats = _heldout_tasks(manifest, holdout_families)
    runner = runner or make_solver_runner(
        grammar=grammar,
        reproducer_grammar=reproducer_grammar,
    )
    ce_gate = evaluate_ce_gate(
        ce_report=ce_report,
        hf_model=hf_model,
        heldout_sft=heldout_sft,
        max_nats=max_nats,
    )
    candidate_runs = runner(candidate, tasks, workdir_path / "candidate", budgets)
    base_runs = runner(base, tasks, workdir_path / "base", budgets)
    format_gate = format_rollback_gate(candidate_runs)
    false_safe = false_safe_gate(
        tasks,
        candidate_runs,
        workdir=workdir_path / "false-safes",
        timeout=budgets.task_timeout_s,
    )
    timing = timing_gate(
        tasks,
        candidate_runs,
        base_runs,
        penalty_s=budgets.task_timeout_s,
    )
    gates = {
        "heldout_assistant_ce": ce_gate,
        "gbnf_format_rollbacks": format_gate,
        "v0_v6_false_safes": false_safe,
        "time_to_proved_commit": timing,
    }
    payload: dict[str, Any] = {
        "schema": EVAL_SCHEMA,
        "manifest": str(Path(manifest).resolve()),
        "manifest_stats": manifest_stats,
        "holdout_families": sorted(
            {str(name).strip().lower() for name in holdout_families if str(name).strip()}
        ),
        "tasks": [
            {
                "id": task.id,
                "family": task.family,
                "editable_paths": list(task.editable_paths),
                "test_targets": list(task.test_targets),
            }
            for task in tasks
        ],
        "candidate": candidate.as_dict(),
        "base": base.as_dict(),
        "budgets": budgets.as_dict(),
        "gates": gates,
        "candidate_runs": list(candidate_runs),
        "base_runs": list(base_runs),
        "passed": all(gate["passed"] for gate in gates.values()),
    }
    _write_report(report, payload)
    payload["_report_path"] = str(report)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--holdout-family",
        action="append",
        required=True,
        help="repo family strictly held out of training (repeatable)",
    )
    parser.add_argument("--workdir", default=str(ROOT / "tmp-live" / "eval-netron-fast"))
    parser.add_argument("--report", default=None)
    parser.add_argument("--candidate-url", required=True)
    parser.add_argument("--candidate-model", required=True)
    parser.add_argument("--candidate-id-slot", type=int, default=0)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-id-slot", type=int, default=0)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--grammar-file", default=str(DEFAULT_GRAMMAR))
    parser.add_argument(
        "--reproducer-grammar-file",
        default=str(DEFAULT_REPRODUCER_GRAMMAR),
    )
    parser.add_argument("--ce-report", default=None)
    parser.add_argument("--hf-model", default=None)
    parser.add_argument("--heldout-sft", default=None)
    parser.add_argument("--max-nats", type=float, default=MAX_ASSISTANT_NATS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--task-timeout", type=float, default=300.0)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=10_000)
    parser.add_argument("--max-requests", type=int, default=32)
    parser.add_argument("--max-diff-lines", type=int, default=200)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.ce_report is None) == (args.hf_model is None):
        parser.error("provide exactly one of --ce-report or --hf-model")
    if args.hf_model and not args.heldout_sft:
        parser.error("--hf-model requires --heldout-sft")
    if not math.isfinite(args.max_nats) or args.max_nats <= 0:
        parser.error("--max-nats must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be non-negative")
    for name in ("request_timeout", "timeout", "task_timeout"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in (
        "max_attempts",
        "max_steps",
        "max_tokens",
        "max_requests",
        "max_diff_lines",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("candidate_id_slot", "base_id_slot"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    try:
        grammar = load_grammar(args.grammar_file)
        reproducer_grammar = load_grammar(args.reproducer_grammar_file)
        budgets = SolveBudgets(
            max_attempts=args.max_attempts,
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            max_requests=args.max_requests,
            max_diff_lines=args.max_diff_lines,
            timeout_s=args.timeout,
            task_timeout_s=args.task_timeout,
        )
        report = evaluate_promotion(
            manifest=args.manifest,
            holdout_families=args.holdout_family,
            workdir=args.workdir,
            candidate=ModelProfile(
                name="candidate",
                base_url=args.candidate_url,
                model=args.candidate_model,
                id_slot=args.candidate_id_slot,
                temperature=args.temperature,
                api_key=args.api_key,
                request_timeout=args.request_timeout,
            ),
            base=ModelProfile(
                name="base",
                base_url=args.base_url,
                model=args.base_model,
                id_slot=args.base_id_slot,
                temperature=args.temperature,
                api_key=args.api_key,
                request_timeout=args.request_timeout,
            ),
            ce_report=args.ce_report,
            hf_model=args.hf_model,
            heldout_sft=args.heldout_sft,
            max_nats=args.max_nats,
            budgets=budgets,
            grammar=grammar,
            reproducer_grammar=reproducer_grammar,
            report_path=args.report,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 2
    compact = {
        "report": report.get("_report_path"),
        "passed": report["passed"],
        "holdout_families": report["holdout_families"],
        "tasks": len(report["tasks"]),
        "gates": {
            name: {
                key: value
                for key, value in gate.items()
                if key not in {"checks", "rows", "metrics", "stages"}
            }
            for name, gate in report["gates"].items()
        },
    }
    print(json.dumps(compact, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
