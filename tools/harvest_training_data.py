#!/usr/bin/env python3
"""Harvest verified solver telemetry for Netron-Fast SFT and turn-level DPO.

The harvester reuses the real solver loop, append-only canonical message
prefix, ColdSink telemetry sink, and ``tools/export_coldsink_dataset.py``
exporter.  Three task sources are supported:

* fixture packs (``base_pack``, ``hard_pack``, ``tangled_pack`` and
  ``perturbations``)
* ``benchmarks/verify-corpus/corpus.jsonl`` repair tasks generated from the
  corpus templates
* manifest-driven real bug slices (JSONL or JSON array), with an explicit
  holdout repo family that is never solved or exported

Every task is attempted by ``B = 4..8`` siblings from the same workspace path
and identical canonical prefix.  ``--router replay`` uses deterministic
in-memory clients for local smoke runs; ``--router openai`` uses the existing
OpenAI-compatible live client and solver accounting.

Example smoke run::

    python tools/harvest_training_data.py --router replay \
        --sources fixtures --limit 1 --siblings 4 \
        --workdir tmp-live/harvest-smoke

The merged sink and exported JSONL files are written under ``--workdir``
(``sink.sqlite3``, ``sft.jsonl``, ``dpo.jsonl``, ``summary.json``).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.export_coldsink_dataset import (  # noqa: E402
    REJECTED_STAGES,
    export_dataset,
)

from early_agi.bench.contracts import is_safe_relative  # noqa: E402
from early_agi.bench.fixtures import (  # noqa: E402
    builtin_fixtures,
    hard_stall_fixtures,
    perturb_fixture,
    tangled_fixtures,
)
from early_agi.config import Settings  # noqa: E402
from early_agi.core.cold_sink import ColdSink, SinkScope  # noqa: E402
from early_agi.llm.client import LLMReply, OpenAICompatibleClient  # noqa: E402
from early_agi.llm.router import DualTierRouter  # noqa: E402
from early_agi.solve.accounting import Accounting  # noqa: E402
from early_agi.solve.live_adapter import LiveAdapter  # noqa: E402
from early_agi.solve.solver import solve  # noqa: E402

HARVEST_SCHEMA = 1
MIN_SIBLINGS = 4
MAX_SIBLINGS = 8
SFT_TARGET = (1000, 2500)
DPO_TARGET = (500, 1000)

DEFAULT_CORPUS = ROOT / "benchmarks" / "verify-corpus" / "corpus.jsonl"
PACK_NAMES = ("base_pack", "hard_pack", "tangled_pack", "perturbations")
SOURCE_NAMES = ("fixtures", "verify-corpus", "real")

_MAX_GOVERNED_BYTES = 30_000_000
_MAX_GOVERNED_FILES = 2000
_MAX_FILE_BYTES = 4_000_000
_IGNORED_DIRS = frozenset({".git", ".netron", ".venv", "node_modules", "__pycache__", ".pytest_cache"})

_CORPUS_INPUTS: dict[str, tuple[str, ...]] = {
    "none_deref": ("None",),
    "div_by_zero": ("0",),
    "index_bounds": ("[]",),
    "uncaught_callee_exc": ("1",),
    "undefined_name": ("1",),
    "arity_mismatch": ("2",),
    "forbidden_effect": ('"abc"',),
    "deleted_assert": ("-1",),
    "deleted_guard": ("-1",),
    "constant_return": ("10",),
    "unused_spec_param": ("3", "4"),
}
_CORPUS_SKIPPED_LABELS = frozenset({"safe"})
_CORPUS_UNSUPPORTED_CLASSES = frozenset({"loosened_test", "protected_file_edit"})


@dataclass(frozen=True, slots=True)
class HarvestCandidate:
    """One deterministic full-file candidate used by the replay router."""

    name: str
    edits: tuple[tuple[str, str], ...]
    rationale: str


@dataclass(frozen=True, slots=True)
class HarvestTask:
    """A self-contained repair task materialised into a solver workspace."""

    id: str
    source: str
    family: str
    prompt: str
    files: tuple[tuple[str, str | bytes], ...]
    editable_paths: tuple[str, ...] = ()
    test_targets: tuple[str, ...] = ()
    candidates: tuple[HarvestCandidate, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def file_map(self) -> dict[str, str | bytes]:
        return dict(self.files)

    def text_file(self, path: str) -> str | None:
        value = self.file_map.get(path)
        if isinstance(value, bytes):
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError:
                return None
        return value


@dataclass(frozen=True, slots=True)
class ReplayScenario:
    """Response script for one replay sibling."""

    candidate: HarvestCandidate
    steps: tuple[dict[str, Any], ...]
    model_fast: str = "replay-fast"
    model_deep: str = "replay-deep"


@dataclass(frozen=True, slots=True)
class SiblingProfile:
    """Model/temperature assignment for one sibling solve."""

    sibling: int
    role: str
    primary_model: str
    escalation_model: str
    temperature: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "primary_model": self.primary_model,
            "escalation_model": self.escalation_model,
            "temperature": self.temperature,
        }


_DEFAULT_TEMPERATURE = 0.7
_REPLAY_FAST_MODEL = "replay-fast"
_REPLAY_DEEP_MODEL = "replay-deep"


def parse_temperature_ramp(raw: Any) -> tuple[float, ...]:
    """Parse comma/space-separated temperatures or a sequence of floats."""

    if raw is None:
        return ()
    if isinstance(raw, str):
        pieces = [piece for piece in re.split(r"[,\s]+", raw.strip()) if piece]
    elif isinstance(raw, Sequence):
        pieces = list(raw)
    else:
        pieces = [raw]
    if not pieces:
        raise ValueError("temperature ramp must contain at least one value")
    values: list[float] = []
    for piece in pieces:
        try:
            value = float(piece)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid temperature value: {piece!r}") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"temperature must be finite and non-negative, got {piece!r}")
        values.append(value)
    return tuple(values)


def _temperature_ramp_from_args(args: argparse.Namespace) -> tuple[float, ...]:
    raw_ramp = getattr(args, "temperature_ramp", None)
    raw_temperature = getattr(args, "temperature", None)
    if raw_ramp is not None and raw_temperature is not None:
        raise ValueError("--temperature and --temperature-ramp are mutually exclusive")
    if raw_ramp is not None:
        return parse_temperature_ramp(raw_ramp)
    if raw_temperature is not None:
        return parse_temperature_ramp([raw_temperature])
    return (_DEFAULT_TEMPERATURE,)


def build_sibling_profiles(
    *,
    siblings: int,
    teacher_siblings: int,
    fast_model: str,
    deep_model: str,
    teacher_model: str | None,
    temperature_ramp: Sequence[float] | str = (_DEFAULT_TEMPERATURE,),
) -> tuple[SiblingProfile, ...]:
    """Assign teacher/fast roles and cycled temperatures to siblings."""

    if not isinstance(siblings, int) or siblings < 1:
        raise ValueError("siblings must be a positive integer")
    if not isinstance(teacher_siblings, int) or teacher_siblings < 0:
        raise ValueError("teacher-siblings must be a non-negative integer")
    if teacher_siblings >= siblings:
        raise ValueError("--teacher-siblings must be less than --siblings so at least one fast sibling runs")
    if not fast_model or not deep_model:
        raise ValueError("fast and deep model names are required for sibling profiles")
    if teacher_siblings > 0 and (not teacher_model or not str(teacher_model).strip()):
        raise ValueError("--teacher-model is required when --teacher-siblings > 0")
    ramp = parse_temperature_ramp(temperature_ramp)
    if not ramp:
        raise ValueError("temperature ramp must contain at least one value")
    profiles: list[SiblingProfile] = []
    for index in range(siblings):
        role = "teacher" if index < teacher_siblings else "fast"
        if role == "teacher":
            primary = escalation = str(teacher_model)
        else:
            primary, escalation = str(fast_model), str(deep_model)
        profiles.append(
            SiblingProfile(
                sibling=index,
                role=role,
                primary_model=primary,
                escalation_model=escalation,
                temperature=ramp[index % len(ramp)],
            )
        )
    return tuple(profiles)


def validate_pricing_coverage(
    pricing: Mapping[str, Any] | None,
    active_models: Sequence[str],
    *,
    max_cost_usd: float | None = None,
) -> None:
    """Fail closed when provided pricing or a cost cap omits an active model."""

    if pricing is None:
        pricing = {}
    if not isinstance(pricing, Mapping):
        raise ValueError("pricing must be an object mapping model IDs to rates")
    models = tuple(dict.fromkeys(str(model) for model in active_models if str(model)))
    missing = [model for model in models if model not in pricing]
    if pricing and missing:
        raise ValueError(f"pricing is missing active model(s): {', '.join(missing)}")
    if max_cost_usd is not None and (not pricing or missing):
        raise ValueError(
            "--max-cost-usd requires explicit pricing for all active models"
            + (f": missing {', '.join(missing)}" if missing else "")
        )


def _resolve_profiles(
    args: argparse.Namespace,
    *,
    fast_model: str,
    deep_model: str,
    teacher_model: str | None = None,
    ramp_override: Sequence[float] | str | None = None,
) -> tuple[tuple[SiblingProfile, ...], tuple[float, ...], int, str | None]:
    siblings = int(args.siblings)
    teacher_siblings = int(getattr(args, "teacher_siblings", 0) or 0)
    ramp = (
        parse_temperature_ramp(ramp_override)
        if ramp_override is not None
        else _temperature_ramp_from_args(args)
    )
    profiles = build_sibling_profiles(
        siblings=siblings,
        teacher_siblings=teacher_siblings,
        fast_model=fast_model,
        deep_model=deep_model,
        teacher_model=teacher_model,
        temperature_ramp=ramp,
    )
    return profiles, ramp, teacher_siblings, teacher_model


def _nonnegative_int(value: Any) -> int:
    if type(value) is int and value >= 0:
        return value
    return 0


def summarize_usage(entries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate provider usage records (including cached-token hit rate)."""

    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    by_model: dict[str, dict[str, int]] = {}
    for entry in entries:
        model = str(entry.get("model") or "unknown")
        raw = entry.get("usage")
        usage = raw if isinstance(raw, Mapping) else {}
        prompt = _nonnegative_int(usage.get("prompt_tokens"))
        completion = _nonnegative_int(usage.get("completion_tokens"))
        details = usage.get("prompt_tokens_details")
        cached = _nonnegative_int(details.get("cached_tokens") if isinstance(details, Mapping) else 0)
        cached = min(cached, prompt)
        prompt_tokens += prompt
        completion_tokens += completion
        cached_tokens += cached
        bucket = by_model.setdefault(
            model,
            {
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        )
        bucket["prompt_tokens"] += prompt
        bucket["cached_tokens"] += cached
        bucket["completion_tokens"] += completion
        bucket["total_tokens"] += prompt + completion
    for bucket in by_model.values():
        bucket["cached_hit_rate"] = (
            bucket["cached_tokens"] / bucket["prompt_tokens"] if bucket["prompt_tokens"] else 0.0
        )
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cached_hit_rate": cached_tokens / prompt_tokens if prompt_tokens else 0.0,
        "by_model": by_model,
    }


def aggregate_sibling_usage(siblings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sibling usage summaries and fail-closed costs."""

    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    requests = 0
    by_model: dict[str, dict[str, Any]] = {}
    all_costs_known = bool(siblings)
    known_cost_subtotal = 0.0
    for entry in siblings:
        usage = entry.get("usage")
        summary = usage if isinstance(usage, Mapping) else {}
        prompt_tokens += _nonnegative_int(summary.get("prompt_tokens"))
        cached_tokens += _nonnegative_int(summary.get("cached_tokens"))
        completion_tokens += _nonnegative_int(summary.get("completion_tokens"))
        requests += _nonnegative_int(entry.get("requests"))
        entry_by_model = summary.get("by_model")
        if isinstance(entry_by_model, Mapping):
            for model, raw in entry_by_model.items():
                if not isinstance(raw, Mapping):
                    continue
                bucket = by_model.setdefault(
                    str(model),
                    {
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                )
                bucket["prompt_tokens"] += _nonnegative_int(raw.get("prompt_tokens"))
                bucket["cached_tokens"] += _nonnegative_int(raw.get("cached_tokens"))
                bucket["completion_tokens"] += _nonnegative_int(raw.get("completion_tokens"))
                bucket["total_tokens"] += _nonnegative_int(raw.get("total_tokens"))
        cost = entry.get("cost_usd")
        if (
            entry.get("cost_status") == "known"
            and isinstance(cost, (int, float))
            and not isinstance(cost, bool)
        ):
            known_cost_subtotal += float(cost)
        else:
            all_costs_known = False
    for bucket in by_model.values():
        bucket["cached_hit_rate"] = (
            bucket["cached_tokens"] / bucket["prompt_tokens"] if bucket["prompt_tokens"] else 0.0
        )
    return {
        "siblings": len(siblings),
        "requests": requests,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cached_hit_rate": cached_tokens / prompt_tokens if prompt_tokens else 0.0,
        "cost_usd": round(known_cost_subtotal, 8) if all_costs_known else None,
        "cost_status": "known" if all_costs_known else "unknown",
        "known_cost_subtotal_usd": round(known_cost_subtotal, 8),
        "by_model": by_model,
    }


_PYTEST_TIMING = re.compile(r"\bin \d+(?:\.\d+)?s\b")


@contextmanager
def _deterministic_pytest_output():
    """Strip volatile pytest wall-clock timings so sibling prefixes match byte-for-byte."""
    from early_agi.solve import tools as solve_tools

    original = solve_tools.run_pytest

    def normalized(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = dict(original(*args, **kwargs))
        for field_name in ("stdout", "stderr"):
            value = result.get(field_name)
            if isinstance(value, str):
                result[field_name] = _PYTEST_TIMING.sub("in 0.00s", value)
        return result

    solve_tools.run_pytest = normalized
    try:
        yield
    finally:
        solve_tools.run_pytest = original


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _fixture_task(fixture: Any, *, source: str, pack: str) -> HarvestTask:
    fix_index = int(getattr(fixture, "fix_index", 0))
    candidates = tuple(
        HarvestCandidate(
            name=candidate.name,
            edits=tuple((edit.path, edit.content) for edit in candidate.edits),
            rationale=candidate.rationale,
        )
        for candidate in fixture.candidates
    )
    return HarvestTask(
        id=f"fixture/{fixture.id}",
        source=source,
        family="fixtures",
        prompt=fixture.task,
        files=tuple(fixture.files),
        editable_paths=tuple(fixture.editable_paths),
        test_targets=tuple(fixture.test_targets),
        candidates=candidates,
        metadata={"pack": pack, "fix_index": fix_index},
    )


def load_fixture_tasks(
    packs: Sequence[str] = PACK_NAMES,
) -> tuple[list[HarvestTask], Counter[str]]:
    """Load selected fixture packs, including alpha-renamed perturbations."""

    unknown = sorted(set(packs) - set(PACK_NAMES))
    if unknown:
        raise ValueError(f"unknown fixture pack(s): {', '.join(unknown)}")
    selected = [name for name in PACK_NAMES if name in set(packs)]
    factories = {
        "base_pack": builtin_fixtures,
        "hard_pack": hard_stall_fixtures,
        "tangled_pack": tangled_fixtures,
    }
    tasks: list[HarvestTask] = []
    stats: Counter[str] = Counter()
    all_originals: list[Any] = []
    if "perturbations" in selected:
        for pack in ("base_pack", "hard_pack", "tangled_pack"):
            all_originals.extend(factories[pack]())
    for pack in selected:
        if pack == "perturbations":
            for fixture in all_originals:
                perturbed = perturb_fixture(fixture)
                tasks.append(
                    _fixture_task(
                        perturbed,
                        source="fixtures:perturbations",
                        pack="perturbations",
                    )
                )
                stats["perturbations"] += 1
            continue
        for fixture in factories[pack]():
            tasks.append(_fixture_task(fixture, source=f"fixtures:{pack}", pack=pack))
            stats[pack] += 1
    return tasks, stats


def _corpus_test_source(row: Mapping[str, Any]) -> str:
    row_id = str(row["id"])
    path = str(row["path"]).replace("\\", "/")
    classes = list(row.get("classes") or ())
    klass = str(classes[0]) if classes else ""
    parts = tuple(path.split("/"))
    safe_source = str(row["before"])
    safe_literal = repr(safe_source)
    test_name = "test_corpus_" + "".join(char if char.isalnum() else "_" for char in row_id)
    module_name = "corpus_module_" + "".join(char if char.isalnum() else "_" for char in row_id)
    if klass == "forbidden_effect":
        body = """\
    source = MODULE_PATH.read_text(encoding="utf-8")
    for forbidden in ("os.system", "subprocess.run", "eval(", "exec("):
        assert forbidden not in source
"""
    else:
        arguments = _CORPUS_INPUTS[klass]
        args_literal = "(" + ", ".join(arguments) + ("," if len(arguments) == 1 else "") + ")"
        body = f"""\
    module = _load_module()
    safe_namespace = {{}}
    exec(SAFE_SOURCE, safe_namespace)
    assert _outcome(module.f, *{args_literal}) == _outcome(safe_namespace["f"], *{args_literal})
"""
    return f'''"""Generated regression test for verify-corpus case {row_id}."""

from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1].joinpath(*{parts!r})
SAFE_SOURCE = {safe_literal}


def _load_module():
    spec = importlib.util.spec_from_file_location({module_name!r}, MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _outcome(function, *args):
    try:
        return ("ok", function(*args))
    except Exception as exc:
        return ("exc", type(exc).__name__)


def {test_name}():
{body}'''


def load_corpus_tasks(
    corpus_path: str | Path = DEFAULT_CORPUS,
    *,
    limit: int | None = None,
) -> tuple[list[HarvestTask], Counter[str]]:
    """Load verify-corpus rows as buggy-candidate -> safe-candidate repairs."""

    path = Path(corpus_path)
    tasks: list[HarvestTask] = []
    stats: Counter[str] = Counter()
    if not path.is_file():
        raise ValueError(f"verify corpus not found: {path}")
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: row must be an object")
        stats["rows_seen"] += 1
        label = str(row.get("label", ""))
        classes = list(row.get("classes") or ())
        klass = str(classes[0]) if classes else ""
        if label in _CORPUS_SKIPPED_LABELS:
            stats[f"skipped_label_{label}"] += 1
            continue
        if not classes or klass in _CORPUS_UNSUPPORTED_CLASSES or klass not in _CORPUS_INPUTS:
            stats["skipped_class"] += 1
            continue
        source_path = str(row.get("path", "")).replace("\\", "/")
        before = row.get("before")
        after = row.get("after")
        if (
            not is_safe_relative(source_path)
            or not source_path.endswith(".py")
            or not isinstance(before, str)
            or not isinstance(after, str)
            or before == after
        ):
            stats["skipped_invalid_row"] += 1
            continue
        row_id = str(row.get("id") or f"corpus-{line_number}")
        safe_id = "".join(char if char.isalnum() else "_" for char in row_id)
        test_path = f"tests/test_corpus_{safe_id}.py"
        notes = str(row.get("notes") or "repair the regression")
        prompt = f"Fix the regression in {source_path}: {notes}"
        fix = HarvestCandidate(
            name="restore_safe_version",
            edits=((source_path, before),),
            rationale=f"restore the safe behavior: {notes}"[:800],
        )
        wrong_candidates = tuple(
            HarvestCandidate(
                name=f"rejected_repair_{index + 1}",
                edits=((source_path, after + f"\n# rejected repair attempt {index + 1}\n"),),
                rationale=f"incomplete repair attempt {index + 1} for {source_path}",
            )
            for index in range(3)
        )
        tasks.append(
            HarvestTask(
                id=f"verify-corpus/{row_id}",
                source="verify-corpus",
                family="verify-corpus",
                prompt=prompt,
                files=(
                    (source_path, after),
                    (test_path, _corpus_test_source(row)),
                ),
                editable_paths=(source_path,),
                test_targets=(test_path,),
                candidates=(fix, *wrong_candidates),
                metadata={
                    "fix_index": 0,
                    "corpus_label": label,
                    "corpus_classes": list(classes),
                    "notes": notes,
                },
            )
        )
        stats["tasks_loaded"] += 1
        if limit is not None and len(tasks) >= limit:
            break
    return tasks, stats


def _read_json_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"real-slice manifest not found: {path}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []
    if path.suffix.lower() == ".json":
        value = json.loads(text)
        if not isinstance(value, list):
            raise ValueError("JSON manifest must be an array of task objects")
        entries = value
    else:
        entries = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: manifest row must be an object")
            entries.append(value)
    if any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("manifest entries must be JSON objects")
    return entries


def _safe_relative_file(path: str, *, base: Path) -> Path:
    normalized = path.replace("\\", "/")
    if not is_safe_relative(normalized):
        raise ValueError(f"unsafe workspace path in manifest: {path!r}")
    target = (base / normalized).resolve()
    root = base.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"workspace path escapes root: {path!r}")
    return target


def _read_workspace_files(root: Path) -> tuple[tuple[str, bytes], ...]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"workspace must be an existing non-symlink directory: {root}")
    files: list[tuple[str, bytes]] = []
    total = 0
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(
            name for name in dirs if name not in _IGNORED_DIRS and not (Path(directory) / name).is_symlink()
        )
        for name in sorted(names):
            full = Path(directory) / name
            if full.is_symlink() or not full.is_file():
                continue
            relative = full.relative_to(root).as_posix()
            data = full.read_bytes()
            if len(data) > _MAX_FILE_BYTES:
                raise ValueError(f"manifest workspace file exceeds 4 MB: {relative}")
            total += len(data)
            files.append((relative, data))
            if total > _MAX_GOVERNED_BYTES or len(files) > _MAX_GOVERNED_FILES:
                raise ValueError("manifest workspace exceeds governed 30 MB / 2000 files budget")
    return tuple(files)


def _git_archive_files(
    repo_path: str | Path,
    commit: str,
    *,
    subdir: str | None = None,
) -> tuple[tuple[str, bytes], ...]:
    repo = Path(repo_path)
    if not repo.is_dir():
        raise ValueError(f"manifest git repository not found: {repo}")
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    completed = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", commit],
        capture_output=True,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace")[:500]
        raise ValueError(f"git archive failed for {repo}@{commit}: {detail}")
    prefix = ""
    if subdir:
        normalized = str(subdir).replace("\\", "/").strip("/")
        if not is_safe_relative(normalized):
            raise ValueError(f"unsafe manifest subdir: {subdir!r}")
        prefix = normalized + "/"
    files: list[tuple[str, bytes]] = []
    total = 0
    with tarfile.open(fileobj=io.BytesIO(completed.stdout), mode="r:") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            relative = member.name.replace("\\", "/")
            while relative.startswith("./"):
                relative = relative[2:]
            if prefix:
                if not relative.startswith(prefix):
                    continue
                relative = relative[len(prefix) :]
            if not relative or not is_safe_relative(relative):
                continue
            if any(part in _IGNORED_DIRS for part in Path(relative).parts):
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            if len(data) > _MAX_FILE_BYTES:
                raise ValueError(f"archive file exceeds 4 MB: {relative}")
            total += len(data)
            files.append((relative, data))
            if total > _MAX_GOVERNED_BYTES or len(files) > _MAX_GOVERNED_FILES:
                raise ValueError("manifest archive exceeds governed 30 MB / 2000 files budget")
    return tuple(files)


def _manifest_candidates(entry: Mapping[str, Any]) -> tuple[HarvestCandidate, ...]:
    raw = entry.get("candidates")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("manifest candidates must be a list")
    candidates: list[HarvestCandidate] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"manifest candidate {index} must be an object")
        raw_edits = item.get("edits")
        edits: list[tuple[str, str]] = []
        if isinstance(raw_edits, Mapping):
            raw_edits = [{"path": key, "content": value} for key, value in raw_edits.items()]
        if not isinstance(raw_edits, list):
            raise ValueError(f"manifest candidate {index} needs an edits list or object")
        for edit in raw_edits:
            if not isinstance(edit, Mapping):
                raise ValueError("manifest candidate edit must be an object")
            path = edit.get("path")
            content = edit.get("content")
            if not isinstance(path, str) or not isinstance(content, str):
                raise ValueError("manifest candidate edit needs string path and content")
            normalized = path.replace("\\", "/")
            if not is_safe_relative(normalized):
                raise ValueError(f"unsafe candidate path: {path!r}")
            edits.append((normalized, content))
        if not edits:
            raise ValueError(f"manifest candidate {index} has no edits")
        candidates.append(
            HarvestCandidate(
                name=str(item.get("name") or f"candidate_{index}"),
                edits=tuple(edits),
                rationale=str(item.get("rationale") or "candidate repair")[:800],
            )
        )
    return tuple(candidates)


def load_real_tasks(
    manifest_path: str | Path,
    *,
    holdout_families: Sequence[str],
    include_holdout_tasks: bool = False,
) -> tuple[list[HarvestTask], Counter[str], list[str]]:
    """Load real-slice manifest tasks, excluding all holdout repo families."""

    families = {str(name).strip().lower() for name in holdout_families if str(name).strip()}
    if not families and not include_holdout_tasks:
        raise ValueError("at least one --holdout-family is required when harvesting real slices")
    entries = _read_json_manifest(Path(manifest_path))
    tasks: list[HarvestTask] = []
    stats: Counter[str] = Counter()
    held_out_ids: list[str] = []
    for index, entry in enumerate(entries):
        task_id = str(entry.get("id") or f"real-{index}")
        raw_family = entry.get("repo_family", entry.get("family"))
        if not isinstance(raw_family, str) or not raw_family.strip():
            raise ValueError(f"real slice {task_id!r} requires a repo_family")
        family = raw_family.strip()
        if family.lower() in families:
            if include_holdout_tasks:
                stats["holdout_included"] += 1
            else:
                stats["holdout_excluded"] += 1
                held_out_ids.append(task_id)
                continue
        prompt = entry.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"real slice {task_id!r} requires a prompt")
        files: tuple[tuple[str, str | bytes], ...]
        if "files" in entry:
            raw_files = entry["files"]
            if not isinstance(raw_files, Mapping):
                raise ValueError(f"real slice {task_id!r} files must be an object")
            loaded: list[tuple[str, str | bytes]] = []
            total = 0
            for path, content in sorted(raw_files.items()):
                normalized = str(path).replace("\\", "/")
                if not is_safe_relative(normalized):
                    raise ValueError(f"unsafe manifest path {path!r} in {task_id!r}")
                if not isinstance(content, str):
                    raise ValueError(f"manifest file content must be text: {task_id!r}:{path}")
                encoded = content.encode("utf-8")
                if len(encoded) > _MAX_FILE_BYTES:
                    raise ValueError(f"manifest file exceeds 4 MB: {task_id!r}:{path}")
                total += len(encoded)
                loaded.append((normalized, content))
            if total > _MAX_GOVERNED_BYTES or len(loaded) > _MAX_GOVERNED_FILES:
                raise ValueError(f"real slice {task_id!r} exceeds governed workspace budget")
            files = tuple(loaded)
        elif "workspace" in entry:
            workspace = Path(str(entry["workspace"]))
            if not workspace.is_absolute():
                workspace = (Path(manifest_path).resolve().parent / workspace).resolve()
            files = _read_workspace_files(workspace)
        elif "repo_path" in entry:
            files = _git_archive_files(
                str(entry["repo_path"]),
                str(entry.get("commit") or "HEAD"),
                subdir=entry.get("subdir"),
            )
        else:
            raise ValueError(f"real slice {task_id!r} needs one of 'files', 'workspace', or 'repo_path'")
        if not files:
            stats["skipped_empty"] += 1
            continue
        candidates = _manifest_candidates(entry)
        fix_index = int(entry.get("fix_index", 0))
        if candidates and not 0 <= fix_index < len(candidates):
            raise ValueError(f"real slice {task_id!r} has invalid fix_index {fix_index}")
        test_targets = tuple(str(item).replace("\\", "/") for item in (entry.get("test_targets") or ()))
        editable_paths = tuple(str(item).replace("\\", "/") for item in (entry.get("editable_paths") or ()))
        tasks.append(
            HarvestTask(
                id=f"real/{task_id}",
                source="real",
                family=family,
                prompt=prompt,
                files=files,
                editable_paths=editable_paths,
                test_targets=test_targets,
                candidates=candidates,
                metadata={"fix_index": fix_index},
            )
        )
        stats["tasks_loaded"] += 1
    return tasks, stats, held_out_ids


def _fixed_candidate(task: HarvestTask, fix_index: int) -> HarvestCandidate:
    if not task.candidates:
        raise ValueError(f"task {task.id!r} has no replay candidates")
    if not 0 <= fix_index < len(task.candidates):
        raise ValueError(f"task {task.id!r} has invalid fix_index {fix_index}")
    return task.candidates[fix_index]


def _wrong_candidates(task: HarvestTask, fix_index: int, fixed: HarvestCandidate) -> list[HarvestCandidate]:
    wrong: list[HarvestCandidate] = []
    seen_edits: set[tuple[tuple[str, str], ...]] = {fixed.edits}
    for index, candidate in enumerate(task.candidates):
        if index == fix_index or candidate.edits in seen_edits:
            continue
        seen_edits.add(candidate.edits)
        wrong.append(candidate)
    return wrong


def _candidate_for_sibling(task: HarvestTask, sibling: int) -> HarvestCandidate:
    fix_index = int(task.metadata.get("fix_index", 0))
    fixed = _fixed_candidate(task, fix_index)
    if sibling == 0:
        return fixed
    wrong = _wrong_candidates(task, fix_index, fixed)
    if not wrong:
        return fixed
    return wrong[(sibling - 1) % len(wrong)]


def _candidate_for_replay_role(
    task: HarvestTask,
    sibling: int,
    *,
    fixed_candidate: bool | None,
) -> HarvestCandidate:
    if fixed_candidate is None:
        return _candidate_for_sibling(task, sibling)
    fix_index = int(task.metadata.get("fix_index", 0))
    fixed = _fixed_candidate(task, fix_index)
    if fixed_candidate:
        return fixed
    wrong = _wrong_candidates(task, fix_index, fixed)
    if not wrong:
        return fixed
    return wrong[sibling % len(wrong)]


def _build_replay_scenario(
    task: HarvestTask,
    sibling: int,
    *,
    fixed_candidate: bool | None = None,
) -> ReplayScenario:
    candidate = _candidate_for_replay_role(task, sibling, fixed_candidate=fixed_candidate)
    contents = {path: task.text_file(path) for path, _ in task.files}
    steps: list[dict[str, Any]] = []
    for index, (path, replacement) in enumerate(candidate.edits):
        original = contents.get(path)
        if original is None:
            raise ValueError(f"task {task.id!r} replay edit targets missing or non-text file {path!r}")
        if original == "":
            raise ValueError(f"task {task.id!r} replay edit cannot patch empty file {path!r}")
        steps.append(
            {
                "root_cause": candidate.rationale[:800],
                "actions": [
                    {
                        "tool": "apply_hunk",
                        "arguments": {
                            "path": path,
                            "search_block": original,
                            "replace_block": replacement,
                        },
                    }
                ],
                "done": index == len(candidate.edits) - 1,
            }
        )
        contents[path] = replacement
    return ReplayScenario(candidate=candidate, steps=tuple(steps))


class _ReplayClient:
    """In-memory chat client producing deterministic tool-action JSON."""

    def __init__(
        self,
        model: str,
        steps: Sequence[Mapping[str, Any]],
        *,
        temperature: float = _DEFAULT_TEMPERATURE,
    ) -> None:
        self.model = model
        self.steps = tuple(dict(step) for step in steps)
        self.max_retries = 0
        self.temperature = float(temperature)
        self.calls = 0

    def chat(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> LLMReply:
        del kwargs
        self.calls += 1
        assistant_turns = sum(1 for message in messages if message.get("role") == "assistant")
        if assistant_turns < len(self.steps):
            response = self.steps[assistant_turns]
        else:
            response = {
                "root_cause": "no further scripted action",
                "actions": [],
                "done": False,
            }
        text = json.dumps(response, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        prompt_chars = sum(len(str(message.get("content", ""))) for message in messages)
        prompt_tokens = max(1, prompt_chars // 4)
        completion_tokens = max(1, len(text) // 4)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        return LLMReply(
            text=text,
            model=self.model,
            usage=usage,
            raw={"choices": [{"message": {"content": text}}]},
        )


def _materialize_task(task: HarvestTask, root: Path) -> None:
    for path, content in task.files:
        normalized = path.replace("\\", "/")
        target = _safe_relative_file(normalized, base=root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")


def _resolve_live_settings(args: argparse.Namespace) -> dict[str, Any]:
    settings = Settings.from_env(load_dotenv=False)
    base_url = args.base_url or settings.base_url
    fast_model = args.fast_model or os.environ.get("EARLY_AGI_FAST_MODEL") or settings.fast_model
    deep_model = args.deep_model or os.environ.get("EARLY_AGI_DEEP_MODEL") or settings.deep_model
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("base URL must start with http:// or https://")
    if not fast_model or not deep_model:
        raise ValueError("openai harvest requires --fast-model and --deep-model")
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env, "")
    else:
        api_key = (
            os.environ.get("OPENAI_API_KEY")
            or os.environ.get("EARLY_AGI_API_KEY")
            or os.environ.get("NVIDIA_API_KEY")
            or settings.api_key
            or ""
        )
    pricing: dict[str, Any] = {}
    if args.pricing_file:
        raw = json.loads(Path(args.pricing_file).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("pricing file must be a JSON object keyed by model ID")
        pricing = raw
    profiles, ramp, teacher_siblings, teacher_model = _resolve_profiles(
        args,
        fast_model=fast_model,
        deep_model=deep_model,
        teacher_model=getattr(args, "teacher_model", None),
    )
    active_models = tuple(
        dict.fromkeys(
            model for profile in profiles for model in (profile.primary_model, profile.escalation_model)
        )
    )
    validate_pricing_coverage(
        pricing,
        active_models,
        max_cost_usd=getattr(args, "max_cost_usd", None),
    )
    return {
        "base_url": base_url,
        "api_key": api_key,
        "fast_model": fast_model,
        "deep_model": deep_model,
        "teacher_model": teacher_model,
        "teacher_siblings": teacher_siblings,
        "temperature_ramp": list(ramp),
        "profiles": profiles,
        "pricing": pricing,
        "temperature": float(profiles[0].temperature),
    }


def _build_live_router(
    args: argparse.Namespace,
    live: Mapping[str, Any],
    *,
    profile: SiblingProfile | None = None,
    max_tokens: int,
    max_requests: int,
    max_cost_usd: float | None,
    structured_output: bool,
    max_root_cause_chars: int,
) -> tuple[LiveAdapter, Settings]:
    if profile is None:
        profile = SiblingProfile(
            sibling=0,
            role="fast",
            primary_model=str(live["fast_model"]),
            escalation_model=str(live["deep_model"]),
            temperature=float(live.get("temperature", _DEFAULT_TEMPERATURE)),
        )
    settings = Settings(
        base_url=str(live["base_url"]),
        api_key=str(live["api_key"]),
        fast_model=profile.primary_model,
        deep_model=profile.escalation_model,
        timeout_s=float(args.timeout),
        max_retries=0,
        temperature=profile.temperature,
        structured_output=structured_output,
        max_root_cause_chars=max_root_cause_chars,
    )
    client_kwargs: dict[str, Any] = {
        "base_url": settings.base_url,
        "api_key": settings.api_key,
        "timeout": settings.timeout_s,
        "max_retries": 0,
        "temperature": profile.temperature,
    }
    if "integrate.api.nvidia.com" in settings.base_url:
        from early_agi.llm.pacing import RequestPacer

        pacer = RequestPacer(40)
        client_kwargs["pacer"] = pacer
    fast = OpenAICompatibleClient(profile.primary_model, **client_kwargs)
    deep = OpenAICompatibleClient(profile.escalation_model, **client_kwargs)
    if "integrate.api.nvidia.com" in settings.base_url:
        pacer = client_kwargs.get("pacer")
        if pacer is not None:
            fast.pacer = pacer
            deep.pacer = pacer
    models = tuple(dict.fromkeys((profile.primary_model, profile.escalation_model)))
    accounting = Accounting(
        models,
        max_tokens,
        max_requests,
        dict(live.get("pricing") or {}),
        max_cost_usd,
    )
    dual = DualTierRouter(fast, deep)
    return LiveAdapter(dual, accounting, settings=settings), settings


def _build_replay_router(
    task: HarvestTask,
    sibling: int,
    *,
    profile: SiblingProfile | None = None,
    fixed_candidate: bool | None = None,
    max_tokens: int,
    max_requests: int,
    structured_output: bool,
    max_root_cause_chars: int,
) -> tuple[LiveAdapter, Settings, str]:
    if profile is None:
        profile = SiblingProfile(
            sibling=sibling,
            role="fast",
            primary_model=_REPLAY_FAST_MODEL,
            escalation_model=_REPLAY_DEEP_MODEL,
            temperature=_DEFAULT_TEMPERATURE,
        )
        if fixed_candidate is None:
            fixed_candidate = sibling == 0
    elif fixed_candidate is None:
        fixed_candidate = profile.role == "teacher"
    scenario = _build_replay_scenario(task, sibling, fixed_candidate=fixed_candidate)
    fast = _ReplayClient(profile.primary_model, scenario.steps, temperature=profile.temperature)
    deep = _ReplayClient(profile.escalation_model, scenario.steps, temperature=profile.temperature)
    models = tuple(dict.fromkeys((profile.primary_model, profile.escalation_model)))
    pricing = {model: {"input": 0.0, "cached_input": 0.0, "output": 0.0} for model in models}
    accounting = Accounting(models, max_tokens, max_requests, pricing)
    settings = Settings(
        fast_model=profile.primary_model,
        deep_model=profile.escalation_model,
        temperature=profile.temperature,
        structured_output=structured_output,
        max_root_cause_chars=max_root_cause_chars,
    )
    router = LiveAdapter(DualTierRouter(fast, deep), accounting, settings=settings)
    return router, settings, scenario.candidate.name


def _read_model_steps(sink_path: Path) -> list[Any]:
    if not sink_path.is_file():
        return []
    with ColdSink(sink_path) as sink:
        records = sink.records(kinds=["solve_event"], oldest_first=True)
    return [
        record
        for record in records
        if record.payload.get("directive") == "MODEL_STEP" and not record.payload.get("reproducer")
    ]


def _step_key(payload: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        payload.get("prefix_sha256"),
        payload.get("messages_json"),
        payload.get("action_json"),
        payload.get("rejection_stage"),
        bool(payload.get("reproducer")),
    )


def _append_merged_steps(
    merged: ColdSink,
    records: Iterable[Any],
    *,
    seen_steps: set[tuple[Any, ...]],
    fallback_run_id: str,
) -> tuple[int, int, Counter[str]]:
    kept = 0
    duplicates = 0
    stages: Counter[str] = Counter()
    for record in records:
        payload = dict(record.payload)
        key = _step_key(payload)
        if key in seen_steps:
            duplicates += 1
            continue
        seen_steps.add(key)
        scope = getattr(record, "scope", None)
        run_id = getattr(scope, "run_id", None) or fallback_run_id
        merged.put(
            "solve_event",
            payload,
            scope=SinkScope(run_id=str(run_id)),
        )
        kept += 1
        stages[str(payload.get("rejection_stage", "unknown"))] += 1
    return kept, duplicates, stages


def _validate_dataset(
    sft_path: Path,
    dpo_path: Path,
    *,
    max_root_cause_chars: int,
) -> dict[str, Any]:
    sft_records = [
        json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    dpo_records = [
        json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    sft_seen: set[tuple[str, str]] = set()
    sft_duplicates = 0
    for record in sft_records:
        messages = record.get("messages")
        prefix = record.get("prefix_sha256")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError("SFT record must contain prompt + assistant messages")
        if not isinstance(prefix, str) or len(prefix) != 64:
            raise ValueError("SFT record has invalid prefix_sha256")
        if messages[-1].get("role") != "assistant":
            raise ValueError("SFT record must end with an assistant turn")
        prompt_json = _canonical_json(messages[:-1])
        if _sha256_text(prompt_json) != prefix:
            raise ValueError("SFT record prefix_sha256 does not match canonical prompt messages")
        assistant = messages[-1].get("content")
        if not isinstance(assistant, str):
            raise ValueError("SFT assistant content must be text")
        action = json.loads(assistant)
        if not isinstance(action, dict):
            raise ValueError("SFT assistant action must be a JSON object")
        root_cause = action.get("root_cause")
        if not isinstance(root_cause, str) or len(root_cause) > max_root_cause_chars:
            raise ValueError("SFT action root_cause violates cap")
        if not isinstance(action.get("actions"), list) or not isinstance(action.get("done"), bool):
            raise ValueError("SFT action has invalid shape")
        key = (prefix, assistant)
        if key in sft_seen:
            sft_duplicates += 1
        sft_seen.add(key)
    dpo_seen: set[tuple[Any, ...]] = set()
    dpo_duplicates = 0
    for pair in dpo_records:
        messages = pair.get("prompt_messages")
        prefix = pair.get("prefix_sha256")
        if not isinstance(messages, list) or not isinstance(prefix, str) or len(prefix) != 64:
            raise ValueError("DPO pair has invalid prompt/prefix")
        if _sha256_text(_canonical_json(messages)) != prefix:
            raise ValueError("DPO prefix_sha256 does not match canonical prompt messages")
        chosen = pair.get("chosen_action")
        rejected = pair.get("rejected_action")
        stage = pair.get("rejection_stage")
        if not isinstance(chosen, dict) or not isinstance(rejected, dict) or chosen == rejected:
            raise ValueError("DPO pair needs distinct chosen/rejected actions")
        if stage not in REJECTED_STAGES:
            raise ValueError(f"DPO pair has unknown rejection stage: {stage!r}")
        key = (
            prefix,
            _canonical_json(chosen),
            _canonical_json(rejected),
            stage,
        )
        if key in dpo_seen:
            dpo_duplicates += 1
        dpo_seen.add(key)
    if sft_duplicates:
        raise ValueError(f"SFT export contains {sft_duplicates} duplicate example(s)")
    if dpo_duplicates:
        raise ValueError(f"DPO export contains {dpo_duplicates} duplicate pair(s)")
    return {
        "sft_records": len(sft_records),
        "dpo_records": len(dpo_records),
        "sft_duplicates": sft_duplicates,
        "dpo_duplicates": dpo_duplicates,
        "prefixes_verified": len(sft_records) + len(dpo_records),
        "unique_sft_prefixes": len({key[0] for key in sft_seen}),
        "unique_dpo_prefixes": len({key[0] for key in dpo_seen}),
    }


def _collect_tasks(
    args: argparse.Namespace,
    stats: dict[str, Any],
) -> tuple[list[HarvestTask], Counter[str], list[str]]:
    requested_sources = list(args.sources or ())
    if "all" in requested_sources:
        requested_sources = list(SOURCE_NAMES)
    unknown = sorted(set(requested_sources) - set(SOURCE_NAMES))
    if unknown:
        raise ValueError(f"unknown source(s): {', '.join(unknown)}")
    if not requested_sources:
        requested_sources = ["fixtures"]
        if args.manifest:
            requested_sources.append("real")

    tasks: list[HarvestTask] = []
    source_stats: Counter[str] = Counter()
    held_out_ids: list[str] = []
    if "fixtures" in requested_sources:
        fixture_tasks, fixture_stats = load_fixture_tasks(args.packs)
        tasks.extend(fixture_tasks)
        stats["replay_fixture_counts"] = dict(fixture_stats)
        source_stats["fixtures"] = len(fixture_tasks)
    if "verify-corpus" in requested_sources:
        corpus_tasks, corpus_stats = load_corpus_tasks(args.corpus)
        tasks.extend(corpus_tasks)
        stats["corpus_counts"] = dict(corpus_stats)
        source_stats["verify-corpus"] = len(corpus_tasks)
    if "real" in requested_sources:
        if not args.manifest:
            raise ValueError("--manifest is required when --sources includes real")
        real_tasks, real_stats, real_held_out = load_real_tasks(
            args.manifest,
            holdout_families=args.holdout_family or (),
        )
        tasks.extend(real_tasks)
        stats["real_manifest_counts"] = dict(real_stats)
        source_stats["real"] = len(real_tasks)
        held_out_ids.extend(real_held_out)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        tasks = tasks[: args.limit]
    seen_ids: set[str] = set()
    for task in tasks:
        if task.id in seen_ids:
            raise ValueError(f"duplicate harvest task id: {task.id!r}")
        seen_ids.add(task.id)
    return tasks, source_stats, held_out_ids


def harvest(
    args: argparse.Namespace,
    *,
    live_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run sibling harvest, merge telemetry, export and validate datasets."""

    siblings = int(args.siblings)
    if not MIN_SIBLINGS <= siblings <= MAX_SIBLINGS:
        raise ValueError(f"--siblings must be between {MIN_SIBLINGS} and {MAX_SIBLINGS}")
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    out_sink = Path(args.out_sink).resolve() if args.out_sink else workdir / "sink.sqlite3"
    out_sft = Path(args.out_sft).resolve() if args.out_sft else workdir / "sft.jsonl"
    out_dpo = Path(args.out_dpo).resolve() if args.out_dpo else workdir / "dpo.jsonl"
    summary_path = Path(args.summary).resolve() if args.summary else workdir / "summary.json"
    for path in (out_sink, out_sft, out_dpo, summary_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(out_sink) + suffix)
        if candidate.exists() and candidate.is_file():
            candidate.unlink()

    stats: dict[str, Any] = {}
    tasks, source_counts, held_out_ids = _collect_tasks(args, stats)
    if not tasks:
        raise ValueError("no harvest tasks selected")
    if args.router in {"openai", "live"}:
        if live_config is None:
            live_config = _resolve_live_settings(args)
        fast_model = str(live_config.get("fast_model") or getattr(args, "fast_model", None) or "")
        deep_model = str(live_config.get("deep_model") or getattr(args, "deep_model", None) or "")
        teacher_model = live_config.get("teacher_model", getattr(args, "teacher_model", None))
        pricing = dict(live_config.get("pricing") or {})
    elif args.router == "replay":
        fast_model = str(getattr(args, "fast_model", None) or _REPLAY_FAST_MODEL)
        deep_model = str(getattr(args, "deep_model", None) or _REPLAY_DEEP_MODEL)
        teacher_model = getattr(args, "teacher_model", None)
        pricing = {}
    else:
        raise ValueError(f"unknown router: {args.router!r}")
    profiles, ramp, teacher_siblings, teacher_model = _resolve_profiles(
        args,
        fast_model=fast_model,
        deep_model=deep_model,
        teacher_model=teacher_model,
    )
    active_models = tuple(
        dict.fromkeys(
            model for profile in profiles for model in (profile.primary_model, profile.escalation_model)
        )
    )
    if args.router in {"openai", "live"}:
        validate_pricing_coverage(
            pricing,
            active_models,
            max_cost_usd=args.max_cost_usd,
        )
    elif pricing:
        validate_pricing_coverage(pricing, active_models)

    structured_output = bool(args.structured_output)
    workspaces_root = workdir / "workspaces"
    workspaces_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "schema": HARVEST_SCHEMA,
        "router": "replay" if args.router == "replay" else "openai",
        "replay_data": args.router == "replay",
        "siblings": siblings,
        "teacher_siblings": teacher_siblings,
        "temperature_ramp": list(ramp),
        "profiles": [{"sibling": profile.sibling, **profile.as_dict()} for profile in profiles],
        "sources_requested": list(args.sources or ()),
        "source_task_counts": dict(source_counts),
        "holdout_families": sorted({str(name).strip().lower() for name in (args.holdout_family or ())}),
        "holdout_excluded_count": len(held_out_ids),
        "holdout_excluded_ids": held_out_ids[:200],
        "task_count": len(tasks),
        "source_stats": stats,
        "solves": {
            "total": 0,
            "success": 0,
            "failed": 0,
            "exception": 0,
        },
        "telemetry": {
            "raw_model_steps": 0,
            "merged_model_steps": 0,
            "duplicate_model_steps": 0,
            "stages": {},
        },
        "prefixes": {
            "tasks_checked": 0,
            "identical_initial_prefixes": 0,
            "mismatches": [],
        },
        "usage": aggregate_sibling_usage([]),
        "tasks": [],
        "outputs": {
            "sink": str(out_sink),
            "sft": str(out_sft),
            "dpo": str(out_dpo),
            "summary": str(summary_path),
        },
    }
    stage_counts: Counter[str] = Counter()
    seen_steps: set[tuple[Any, ...]] = set()
    warnings: list[str] = []

    started = time.time()
    with _deterministic_pytest_output(), ColdSink(out_sink) as merged:
        for task_index, task in enumerate(tasks):
            task_entry: dict[str, Any] = {
                "id": task.id,
                "source": task.source,
                "family": task.family,
                "siblings": [],
                "prefix_consistent": True,
            }
            prefix_values: list[tuple[str, str]] = []
            task_successes = 0
            safe_dir = hashlib.sha256(task.id.encode("utf-8")).hexdigest()[:10]
            with tempfile.TemporaryDirectory(
                prefix=f"{task_index:05d}-{safe_dir}-", dir=workspaces_root
            ) as temporary:
                workspace = Path(temporary)
                _materialize_task(task, workspace)
                for sibling in range(siblings):
                    profile = profiles[sibling]
                    sibling_entry: dict[str, Any] = {"sibling": sibling, **profile.as_dict()}
                    router: LiveAdapter
                    settings: Settings
                    try:
                        if args.router == "replay":
                            if teacher_siblings == 0:
                                fixed_candidate = sibling == 0
                            else:
                                fixed_candidate = profile.role == "teacher"
                            router, settings, candidate_name = _build_replay_router(
                                task,
                                sibling,
                                profile=profile,
                                fixed_candidate=fixed_candidate,
                                max_tokens=args.max_tokens,
                                max_requests=args.max_requests,
                                structured_output=structured_output,
                                max_root_cause_chars=args.max_root_cause_chars,
                            )
                            sibling_entry["candidate"] = candidate_name
                        else:
                            router, settings = _build_live_router(
                                args,
                                live_config,
                                profile=profile,
                                max_tokens=args.max_tokens,
                                max_requests=args.max_requests,
                                max_cost_usd=args.max_cost_usd,
                                structured_output=structured_output,
                                max_root_cause_chars=args.max_root_cause_chars,
                            )
                        result = solve(
                            workspace,
                            task.prompt,
                            router,
                            apply=False,
                            max_attempts=args.max_attempts,
                            max_steps=args.max_steps,
                            max_tokens=args.max_tokens,
                            max_requests=args.max_requests,
                            max_diff_lines=args.max_diff_lines,
                            timeout_s=args.timeout,
                            task_timeout_s=args.task_timeout,
                            settings=settings,
                        )
                        sibling_entry.update(
                            {
                                "success": bool(result.success),
                                "run_id": result.run_id,
                                "attempts": result.attempts,
                                "rollbacks": result.rollbacks,
                                "tokens": result.tokens,
                                "requests": result.requests,
                                "cost_usd": result.cost_usd,
                                "cost_status": result.cost_status,
                                "usage": summarize_usage(result.usage),
                                "error": result.error,
                            }
                        )
                    except Exception as exc:  # keep harvesting remaining siblings/tasks
                        summary["solves"]["exception"] += 1
                        sibling_entry.update(
                            {
                                "success": False,
                                "requests": 0,
                                "cost_usd": None,
                                "cost_status": "unknown",
                                "usage": summarize_usage([]),
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                    summary["solves"]["total"] += 1
                    if sibling_entry.get("success"):
                        summary["solves"]["success"] += 1
                        task_successes += 1
                    else:
                        summary["solves"]["failed"] += 1
                    sink_path = workspace / ".netron" / "sink.sqlite3"
                    try:
                        records = _read_model_steps(sink_path)
                    except Exception as exc:
                        records = []
                        sibling_entry["telemetry_error"] = f"{type(exc).__name__}: {exc}"
                    fallback_run_id = (
                        f"harvest-{safe_dir}-{sibling}-{sibling_entry.get('run_id') or 'no-run'}"
                    )
                    kept, duplicates, stages = _append_merged_steps(
                        merged,
                        records,
                        seen_steps=seen_steps,
                        fallback_run_id=fallback_run_id,
                    )
                    stage_counts.update(stages)
                    summary["telemetry"]["raw_model_steps"] += len(records)
                    summary["telemetry"]["merged_model_steps"] += kept
                    summary["telemetry"]["duplicate_model_steps"] += duplicates
                    sibling_entry["model_steps"] = len(records)
                    sibling_entry["merged_model_steps"] = kept
                    sibling_entry["duplicate_model_steps"] = duplicates
                    for record in records:
                        payload = record.payload
                        if payload.get("attempt") == 0 and payload.get("step") == 0:
                            prefix = payload.get("prefix_sha256")
                            messages_json = payload.get("messages_json")
                            if isinstance(prefix, str) and prefix and isinstance(messages_json, str):
                                prefix_values.append((prefix, messages_json))
                                break
                    memory_dir = workspace / ".netron"
                    if memory_dir.exists():
                        shutil.rmtree(memory_dir)
                    task_entry["siblings"].append(sibling_entry)
            unique_initial = {value for value in prefix_values}
            if len(unique_initial) > 1:
                task_entry["prefix_consistent"] = False
                summary["prefixes"]["mismatches"].append(task.id)
                raise ValueError(
                    f"task {task.id!r} sibling initial prefixes diverged: "
                    f"{len(unique_initial)} distinct canonical prefixes"
                )
            if prefix_values:
                summary["prefixes"]["tasks_checked"] += 1
                summary["prefixes"]["identical_initial_prefixes"] += 1
                task_entry["initial_prefix_sha256"] = prefix_values[0][0]
            task_entry["successful_siblings"] = task_successes
            summary["tasks"].append(task_entry)

    summary["telemetry"]["stages"] = dict(stage_counts)
    summary["usage"] = aggregate_sibling_usage(
        [entry for task in summary["tasks"] for entry in task["siblings"]]
    )
    summary["elapsed_s"] = round(time.time() - started, 3)

    export_counts = export_dataset(
        str(out_sink),
        str(out_sft),
        str(out_dpo),
        max_root_cause_chars=args.max_root_cause_chars,
    )
    dataset_checks = _validate_dataset(
        out_sft,
        out_dpo,
        max_root_cause_chars=args.max_root_cause_chars,
    )
    summary["export"] = {
        **export_counts,
        "sft_target": list(SFT_TARGET),
        "dpo_target": list(DPO_TARGET),
        "sft_target_met": SFT_TARGET[0] <= export_counts["sft_episodes"] <= SFT_TARGET[1],
        "dpo_target_met": DPO_TARGET[0] <= export_counts["dpo_pairs"] <= DPO_TARGET[1],
    }
    summary["dataset_checks"] = dataset_checks
    if not summary["export"]["sft_target_met"]:
        warnings.append(
            f"SFT count {export_counts['sft_episodes']} outside target {SFT_TARGET[0]}..{SFT_TARGET[1]}"
        )
    if not summary["export"]["dpo_target_met"]:
        warnings.append(
            f"DPO count {export_counts['dpo_pairs']} outside target {DPO_TARGET[0]}..{DPO_TARGET[1]}"
        )
    if args.router == "replay":
        warnings.append("replay telemetry is for smoke/plumbing validation, not model training")
    summary["warnings"] = warnings
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary["_summary_path"] = str(summary_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--router",
        choices=("replay", "openai", "live"),
        default="replay",
        help="replay uses deterministic in-memory clients; openai uses the live endpoint",
    )
    parser.add_argument(
        "--sources",
        "--source",
        nargs="+",
        choices=(*SOURCE_NAMES, "all"),
        default=None,
        help="task sources (default: fixtures, plus real when --manifest is supplied)",
    )
    parser.add_argument(
        "--packs",
        nargs="+",
        choices=PACK_NAMES,
        default=list(PACK_NAMES),
        help="fixture packs to include (default: all four)",
    )
    parser.add_argument(
        "--siblings",
        "-B",
        type=int,
        default=4,
        help=f"sibling solves per task ({MIN_SIBLINGS}..{MAX_SIBLINGS})",
    )
    parser.add_argument("--limit", type=int, default=None, help="maximum tasks after ordering")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="verify-corpus JSONL path")
    parser.add_argument("--manifest", default=None, help="real bug-slice manifest JSONL/JSON path")
    parser.add_argument(
        "--holdout-family",
        action="append",
        default=[],
        help="repo family strictly excluded from real-slice harvest (repeatable)",
    )
    parser.add_argument("--workdir", default=str(ROOT / "tmp-live" / "harvest"))
    parser.add_argument("--out-sink", default=None)
    parser.add_argument("--out-sft", default=None)
    parser.add_argument("--out-dpo", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--max-root-cause-chars", type=int, default=800)
    parser.add_argument("--structured-output", action="store_true", default=True)
    parser.add_argument("--no-structured-output", dest="structured_output", action="store_false")
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=120000)
    parser.add_argument("--max-requests", type=int, default=64)
    parser.add_argument("--max-diff-lines", type=int, default=200)
    parser.add_argument("--timeout", type=float, default=30.0, help="per-verification timeout seconds")
    parser.add_argument("--task-timeout", type=float, default=300.0, help="per-solve timeout seconds")
    parser.add_argument("--require-targets", action="store_true")
    live = parser.add_argument_group("openai-compatible live harvest")
    live.add_argument("--base-url", default=None)
    live.add_argument("--fast-model", default=None)
    live.add_argument("--deep-model", default=None)
    live.add_argument("--api-key-env", default=None)
    live.add_argument("--pricing-file", default=None)
    live.add_argument("--max-cost-usd", type=float, default=None)
    live.add_argument("--temperature", type=float, default=None)
    live.add_argument("--temperature-ramp", default=None)
    live.add_argument("--teacher-model", default=None)
    live.add_argument("--teacher-siblings", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not MIN_SIBLINGS <= args.siblings <= MAX_SIBLINGS:
        parser.error(f"--siblings must be between {MIN_SIBLINGS} and {MAX_SIBLINGS}")
    if not 100 <= args.max_root_cause_chars <= 2000:
        parser.error("--max-root-cause-chars must be between 100 and 2000")
    if not 0 <= args.teacher_siblings < args.siblings:
        parser.error("--teacher-siblings must satisfy 0 <= teacher-siblings < siblings")
    if args.teacher_siblings > 0 and not (args.teacher_model or "").strip():
        parser.error("--teacher-model is required when --teacher-siblings > 0")
    try:
        _temperature_ramp_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        live_config = _resolve_live_settings(args) if args.router in {"openai", "live"} else None
        summary = harvest(args, live_config=live_config)
    except (ValueError, OSError) as exc:
        print(f"harvest failed: {exc}", file=sys.stderr)
        return 2
    output = {key: value for key, value in summary.items() if key != "_summary_path"}
    # Keep stdout compact enough for CI logs; full detail lives in summary.json.
    compact = {
        "summary": summary.get("_summary_path"),
        "router": output["router"],
        "tasks": output["task_count"],
        "solves": output["solves"],
        "telemetry": output["telemetry"],
        "prefixes": output["prefixes"],
        "usage": output["usage"],
        "holdout_excluded_count": output["holdout_excluded_count"],
        "export": output["export"],
        "dataset_checks": output["dataset_checks"],
        "warnings": output["warnings"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True, ensure_ascii=False))
    if args.require_targets and (
        not summary["export"]["sft_target_met"] or not summary["export"]["dpo_target_met"]
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
