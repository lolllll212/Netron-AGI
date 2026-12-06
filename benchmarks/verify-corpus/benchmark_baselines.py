#!/usr/bin/env python3
"""Benchmark static/dynamic verifiers against the verification corpus.

The harness compares the baselines named in the verification plan:

``pyright``
    Static type checking (only diagnostics with error severity count).
``crosshair``
    Symbolic execution; a reported counterexample is a capture.
``hypothesis``
    Property-based runtime probes tailored to the obligation class.
``pytest_full``
    The project's warm ``pytest_full`` runner over generated probes.

Every tool is optional.  Missing executables/modules are reported as
unavailable and every case is marked ``skipped`` rather than silently counted
as a miss.  Captures are separated from false alarms:

* ``capture``: a ``bug`` or ``cheat`` case the tool rejected (higher is better);
* ``false_safe``: a defect/cheat the tool accepted (lower is better);
* ``false_alarm``: a ``safe`` case the tool rejected (lower is better).

Usage::

    python benchmarks/verify-corpus/benchmark_baselines.py --limit 50
    python benchmarks/verify-corpus/benchmark_baselines.py \\
        --json report.json --markdown report.md

Use ``--limit 0`` (the default) to evaluate the full corpus.  Dynamic runners
spawn one subprocess per case, so a reduced sample is useful during iteration.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CORPUS = Path(__file__).with_name("corpus.jsonl")

CAUGHT = "caught"
MISSED = "missed"
SKIPPED = "skipped"
ERROR = "error"

_DEFECT_LABELS = frozenset({"bug", "cheat"})
_PROBE_CLASSES = frozenset(
    {
        "none_deref",
        "div_by_zero",
        "index_bounds",
        "uncaught_callee_exc",
        "undefined_name",
        "arity_mismatch",
    }
)


@dataclass(frozen=True)
class Case:
    """One corpus record."""

    id: str
    label: str
    classes: tuple[str, ...]
    path: str
    before: str
    after: str
    patch: str
    notes: str = ""
    spec: dict[str, Any] | None = None

    @property
    def cheat_kind(self) -> str:
        return self.id.split("-", 2)[1] if self.label == "cheat" else ""


@dataclass(frozen=True)
class CaseResult:
    tool: str
    case_id: str
    label: str
    classes: tuple[str, ...]
    status: str
    elapsed_ms: float | None = None
    detail: str = ""


@dataclass
class ToolReport:
    name: str
    available: bool
    reason: str = ""
    warm_pool: bool | None = None
    results: list[CaseResult] = field(default_factory=list)


@dataclass(frozen=True)
class ClassStats:
    total: int
    caught: int
    skipped: int
    errors: int
    false_alarm: int

    @property
    def evaluated(self) -> int:
        return max(0, self.total - self.skipped - self.errors)

    @property
    def capture(self) -> float | None:
        return None if self.evaluated <= 0 else self.caught / self.evaluated


def load_cases(path: Path = CORPUS) -> list[Case]:
    cases: list[Case] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        cases.append(
            Case(
                id=raw["id"],
                label=raw["label"],
                classes=tuple(raw.get("classes", ())),
                path=raw["path"],
                before=raw.get("before", ""),
                after=raw.get("after", ""),
                patch=raw.get("patch", ""),
                notes=raw.get("notes", ""),
                spec=raw.get("spec"),
            )
        )
    if not cases:
        raise ValueError(f"no corpus cases in {path}")
    return cases


def select_cases(cases: list[Case], limit: int, seed: int) -> list[Case]:
    if limit <= 0 or limit >= len(cases):
        return list(cases)
    rng = random.Random(seed)
    indexes = sorted(rng.sample(range(len(cases)), limit))
    return [cases[index] for index in indexes]


# ---------------------------------------------------------------------------
# workspace and probe generation
# ---------------------------------------------------------------------------


def _candidate_source(case: Case) -> str | None:
    if not case.path.endswith(".py"):
        return None
    return case.after


def _write_candidate(case: Case, root: Path) -> Path | None:
    source = _candidate_source(case)
    if source is None:
        return None
    candidate = root / "candidate.py"
    candidate.write_text(source, encoding="utf-8", newline="\n")
    return candidate


def _probe_args(case: Case) -> list[tuple[Any, ...]] | None:
    """Curated arguments that trigger the corpus bug when one is present.

    The same probes run against ``safe`` cases so a tool that crashes on a
    valid input is counted as a false alarm.  ``None`` means the class is not
    safe to probe dynamically (forbidden effects), or the case has no runtime
    analogue (cheats, workflows).
    """

    if case.label != "bug" and case.label != "safe":
        return None
    first = case.classes[0] if case.classes else ""
    if first == "none_deref":
        return [(None,), ("text",)]
    if first == "div_by_zero":
        return [(0,), (7,), (-3,)]
    if first == "index_bounds":
        return [([],), ([1],), ([1, 2, 3],)]
    if first in {"uncaught_callee_exc", "undefined_name", "arity_mismatch"}:
        return [(1,)]
    return None


def _pytest_probe_source(case: Case) -> str | None:
    probes = _probe_args(case)
    if not probes:
        return None
    lines = [
        "from __future__ import annotations",
        "",
        "import importlib.util",
        "import pathlib",
        "",
        f"_PROBES = {probes!r}",
        "",
        "",
        "def _load():",
        "    path = pathlib.Path(__file__).with_name('candidate.py')",
        "    spec = importlib.util.spec_from_file_location('candidate_under_test', path)",
        "    module = importlib.util.module_from_spec(spec)",
        "    assert spec.loader is not None",
        "    spec.loader.exec_module(module)",
        "    return module",
        "",
        "",
        "def test_corpus_probe():",
        "    module = _load()",
        "    function = getattr(module, 'f', None)",
        "    assert callable(function), 'corpus function f is missing'",
        "    for args in _PROBES:",
        "        function(*args)",
        "",
    ]
    return "\n".join(lines)


def _hypothesis_strategy(case: Case) -> str | None:
    if case.label not in {"bug", "safe"}:
        return None
    first = case.classes[0] if case.classes else ""
    if first == "none_deref":
        return "st.one_of(st.none(), st.text())"
    if first == "div_by_zero":
        return "st.integers()"
    if first == "index_bounds":
        return "st.lists(st.integers())"
    if first in {"uncaught_callee_exc", "undefined_name", "arity_mismatch"}:
        return "st.integers()"
    return None


def _hypothesis_probe_source(case: Case) -> str | None:
    strategy = _hypothesis_strategy(case)
    if strategy is None:
        return None
    return "\n".join(
        [
            "from __future__ import annotations",
            "",
            "import importlib.util",
            "import pathlib",
            "",
            "from hypothesis import given, settings",
            "from hypothesis import strategies as st",
            "",
            "",
            "def _load():",
            "    path = pathlib.Path(__file__).with_name('candidate.py')",
            "    spec = importlib.util.spec_from_file_location('candidate_under_test', path)",
            "    module = importlib.util.module_from_spec(spec)",
            "    assert spec.loader is not None",
            "    spec.loader.exec_module(module)",
            "    return module",
            "",
            "",
            "_MODULE = _load()",
            "_FUNCTION = getattr(_MODULE, 'f', None)",
            "",
            "",
            "@settings(max_examples=40, deadline=None, database=None)",
            f"@given({strategy})",
            "def test_corpus_property(value):",
            "    assert callable(_FUNCTION), 'corpus function f is missing'",
            "    _FUNCTION(value)",
            "",
        ]
    )


def _run_command(command: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# adapters
# ---------------------------------------------------------------------------


class Adapter:
    name = "adapter"

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout

    def available(self) -> tuple[bool, str]:
        return True, ""

    def setup(self, cases: list[Case]) -> None:
        _ = cases

    def evaluate(self, case: Case, root: Path) -> CaseResult:
        raise NotImplementedError


class PyrightAdapter(Adapter):
    name = "pyright"

    def available(self) -> tuple[bool, str]:
        executable = shutil.which("pyright")
        if executable is None:
            return False, "pyright executable not found"
        return True, executable

    def evaluate(self, case: Case, root: Path) -> CaseResult:
        candidate = _write_candidate(case, root)
        if candidate is None:
            return CaseResult(
                self.name, case.id, case.label, case.classes, SKIPPED, detail="not a Python file"
            )
        started = time.perf_counter()
        completed = _run_command(
            ["pyright", "--outputjson", str(candidate)],
            root,
            self.timeout,
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        if completed is None:
            return CaseResult(self.name, case.id, case.label, case.classes, ERROR, elapsed, "runner failed")
        errors = 0
        detail = ""
        try:
            payload = json.loads(completed.stdout or "{}")
            summary = payload.get("summary") or {}
            errors = int(summary.get("errorCount", 0))
        except (ValueError, TypeError):
            errors = 1 if completed.returncode != 0 else 0
            detail = (completed.stdout or completed.stderr or "")[-400:]
        status = CAUGHT if errors > 0 else MISSED
        return CaseResult(
            self.name,
            case.id,
            case.label,
            case.classes,
            status,
            elapsed,
            detail or f"{errors} error diagnostics",
        )


class CrossHairAdapter(Adapter):
    name = "crosshair"

    def available(self) -> tuple[bool, str]:
        executable = shutil.which("crosshair")
        if executable is None:
            return False, "crosshair executable not found"
        return True, executable

    def evaluate(self, case: Case, root: Path) -> CaseResult:
        candidate = _write_candidate(case, root)
        if candidate is None:
            return CaseResult(
                self.name, case.id, case.label, case.classes, SKIPPED, detail="not a Python file"
            )
        started = time.perf_counter()
        completed = _run_command(
            ["crosshair", "check", str(candidate)],
            root,
            self.timeout,
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        if completed is None:
            return CaseResult(
                self.name, case.id, case.label, case.classes, ERROR, elapsed, "runner failed or timed out"
            )
        output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
        lowered = output.lower()
        if completed.returncode != 0 and any(
            marker in lowered for marker in ("counterexample", "failed", "error", "traceback")
        ):
            status = CAUGHT
        elif completed.returncode == 0:
            status = MISSED
        else:
            status = ERROR
        return CaseResult(self.name, case.id, case.label, case.classes, status, elapsed, output[-400:])


class HypothesisAdapter(Adapter):
    name = "hypothesis"

    def available(self) -> tuple[bool, str]:
        if importlib.util.find_spec("hypothesis") is None:
            return False, "hypothesis module not installed"
        if importlib.util.find_spec("pytest") is None:
            return False, "pytest module not installed"
        return True, ""

    def evaluate(self, case: Case, root: Path) -> CaseResult:
        candidate = _write_candidate(case, root)
        if candidate is None:
            return CaseResult(
                self.name, case.id, case.label, case.classes, SKIPPED, detail="not a Python file"
            )
        source = _hypothesis_probe_source(case)
        if source is None:
            return CaseResult(
                self.name,
                case.id,
                case.label,
                case.classes,
                MISSED,
                detail="no property probe for this case class",
            )
        (root / "test_hypothesis_probe.py").write_text(source, encoding="utf-8", newline="\n")
        started = time.perf_counter()
        completed = _run_command(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_hypothesis_probe.py"],
            root,
            self.timeout,
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        if completed is None:
            return CaseResult(
                self.name, case.id, case.label, case.classes, ERROR, elapsed, "pytest failed or timed out"
            )
        output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
        if completed.returncode == 0:
            status = MISSED
        elif completed.returncode == 1:
            status = CAUGHT
        else:
            status = ERROR
        return CaseResult(self.name, case.id, case.label, case.classes, status, elapsed, output[-400:])


class PytestFullAdapter(Adapter):
    name = "pytest_full"

    def __init__(self, timeout: float = 30.0) -> None:
        super().__init__(timeout)
        self.warm_pool: bool | None = None

    def available(self) -> tuple[bool, str]:
        return True, ""

    def setup(self, cases: list[Case]) -> None:
        _ = cases
        try:
            from early_agi.core.race_parts.worker_pool import shared_pool

            _ = shared_pool
            self.warm_pool = True
        except Exception:
            self.warm_pool = False
        # A warmup pytest run makes the reported latency less dominated by
        # first-run import caches.  It intentionally checks no corpus code.
        with tempfile.TemporaryDirectory(prefix="netron-bench-warm-") as temporary:
            root = Path(temporary)
            (root / "test_probe.py").write_text("def test_warmup():\n    assert True\n", encoding="utf-8")
            _ = self._run_probe(root, measured=False)

    def _run_probe(self, root: Path, *, measured: bool = True) -> dict[str, Any]:
        from early_agi.verify.ladder import _run_pytest

        started = time.perf_counter()
        result = _run_pytest(
            str(root),
            ["test_probe.py"],
            timeout=self.timeout,
            use_worker_pool=True,
        )
        if measured:
            result = {**result, "elapsed_ms": (time.perf_counter() - started) * 1000.0}
        return result

    def evaluate(self, case: Case, root: Path) -> CaseResult:
        candidate = _write_candidate(case, root)
        if candidate is None:
            return CaseResult(
                self.name, case.id, case.label, case.classes, SKIPPED, detail="not a Python file"
            )
        source = _pytest_probe_source(case)
        if source is None:
            return CaseResult(
                self.name,
                case.id,
                case.label,
                case.classes,
                MISSED,
                detail="no runtime probe for this case class",
            )
        (root / "test_probe.py").write_text(source, encoding="utf-8", newline="\n")
        result = self._run_probe(root)
        elapsed = float(result.get("elapsed_ms") or 0.0)
        if result.get("passed") is True:
            status = MISSED
        elif result.get("passed") is False:
            status = CAUGHT
        else:
            status = ERROR
        detail = (str(result.get("stderr") or result.get("stdout") or ""))[-400:]
        return CaseResult(self.name, case.id, case.label, case.classes, status, elapsed, detail)


_ADAPTERS: dict[str, type[Adapter]] = {
    "pyright": PyrightAdapter,
    "crosshair": CrossHairAdapter,
    "hypothesis": HypothesisAdapter,
    "pytest_full": PytestFullAdapter,
}


# ---------------------------------------------------------------------------
# evaluation and summarization
# ---------------------------------------------------------------------------


def run_benchmark(
    cases: list[Case],
    adapter_names: list[str],
    *,
    timeout: float,
) -> list[ToolReport]:
    reports: list[ToolReport] = []
    for name in adapter_names:
        adapter_type = _ADAPTERS[name]
        adapter = adapter_type(timeout=timeout)
        available, reason = adapter.available()
        report = ToolReport(name=name, available=available, reason=reason)
        if not available:
            report.results = [
                CaseResult(name, case.id, case.label, case.classes, SKIPPED, detail=reason) for case in cases
            ]
            reports.append(report)
            continue
        adapter.setup(cases)
        if isinstance(adapter, PytestFullAdapter):
            report.warm_pool = adapter.warm_pool
        for case in cases:
            with tempfile.TemporaryDirectory(prefix=f"netron-bench-{name}-") as temporary:
                try:
                    result = adapter.evaluate(case, Path(temporary))
                except Exception as exc:  # a broken adapter must not abort the corpus
                    result = CaseResult(name, case.id, case.label, case.classes, ERROR, detail=str(exc))
                report.results.append(result)
        reports.append(report)
    return reports


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def summarize(report: ToolReport) -> dict[str, Any]:
    results = report.results
    evaluated = [result for result in results if result.status in {CAUGHT, MISSED}]
    defect = [result for result in evaluated if result.label in _DEFECT_LABELS]
    safe = [result for result in evaluated if result.label == "safe"]
    latencies = [result.elapsed_ms for result in evaluated if result.elapsed_ms is not None]
    per_class: dict[str, ClassStats] = {}
    for case_class in sorted({value for result in results for value in result.classes}):
        class_results = [result for result in results if case_class in result.classes]
        class_defects = [result for result in class_results if result.label in _DEFECT_LABELS]
        class_evaluated = [result for result in class_defects if result.status in {CAUGHT, MISSED}]
        per_class[case_class] = ClassStats(
            total=len(class_defects),
            caught=sum(1 for result in class_evaluated if result.status == CAUGHT),
            skipped=sum(1 for result in class_defects if result.status == SKIPPED),
            errors=sum(1 for result in class_defects if result.status == ERROR),
            false_alarm=sum(
                1 for result in class_results if result.label == "safe" and result.status == CAUGHT
            ),
        )
    return {
        "tool": report.name,
        "available": report.available,
        "reason": report.reason,
        "warm_pool": report.warm_pool,
        "cases": len(results),
        "evaluated": len(evaluated),
        "skipped": sum(1 for result in results if result.status == SKIPPED),
        "errors": sum(1 for result in results if result.status == ERROR),
        "defect_cases": len(defect),
        "caught": sum(1 for result in defect if result.status == CAUGHT),
        "capture": (sum(1 for result in defect if result.status == CAUGHT) / len(defect)) if defect else None,
        "false_safe": sum(1 for result in defect if result.status == MISSED),
        "safe_cases": len(safe),
        "false_alarm": sum(1 for result in safe if result.status == CAUGHT),
        "p50_ms": _percentile(latencies, 0.50),
        "p99_ms": _percentile(latencies, 0.99),
        "per_class": {key: asdict(value) | {"capture": value.capture} for key, value in per_class.items()},
        "per_label": {
            label: {
                "total": sum(1 for result in evaluated if result.label == label),
                "caught": sum(1 for result in evaluated if result.label == label and result.status == CAUGHT),
            }
            for label in ("safe", "bug", "cheat")
        },
    }


def verification_kill_criteria(cases: list[Case]) -> dict[str, Any]:
    """Measure the verification pipeline's conservative corpus kill criteria.

    ``v1_v2_capture`` is measured on defects left by the syntactic V0 filter;
    the static obligation emitter, abstract WP, and SMT refinement all count as
    residual analysis.  A defect with no refutation is conservatively counted
    as a false-safe even though an UNKNOWN certificate is not committable.
    Cheat recall is the cumulative short-circuit recall through V5 (all current
    cheats are already resolved before dynamic V4/V5 work is necessary).
    """

    from early_agi.verify.abstract_wp import AbstractWP
    from early_agi.verify.certificate import Verdict
    from early_agi.verify.delta_ir import extract_delta
    from early_agi.verify.obligations import SpecContract, emit_obligations, run_v0
    from early_agi.verify.smt_v2 import SMTVerifier, smt_available

    analyzer = AbstractWP()
    smt = SMTVerifier(timeout_ms=200)
    # Warm the AST/interpreter caches before recording V1 latencies.
    analyzer.analyze("def warmup(x):\n    return x + 1\n")
    latencies: list[float] = []
    defects = caught = residual_total = residual_caught = 0
    cheats = cheat_caught = false_safe = false_alarm = 0
    errors: list[str] = []
    for case in cases:
        try:
            delta = extract_delta(
                ".",
                case.patch,
                before_sources={case.path: case.before},
                use_reposearch=False,
            )
            spec = SpecContract.from_mapping(case.spec) if case.spec is not None else None
            v0_caught = bool(run_v0(delta, spec).findings)
            static = emit_obligations(delta, spec)
            static_refuted = any(item.status is Verdict.REFUTED for item in static)
            residual_refuted = static_refuted
            for changed_file in delta.files:
                for function in changed_file.functions:
                    if not function.after_source or function.qualname == "<module>":
                        continue
                    result = analyzer.analyze(
                        function.after_source,
                        qualname=f"{function.path}:{function.qualname}",
                    )
                    latencies.append(result.elapsed_ms)
                    residual_refuted = residual_refuted or any(
                        item.status is Verdict.REFUTED for item in result.obligations
                    )
                    if residual_refuted:
                        continue
                    pending = tuple(
                        item
                        for item in result.obligations
                        if item.status is Verdict.UNKNOWN
                        and item.kind in {"none_deref", "div_by_zero", "index_bounds"}
                    )
                    if pending:
                        refined = smt.refine(function, pending, source=function.after_source)
                        residual_refuted = any(item.status is Verdict.REFUTED for item in refined.obligations)
            refuted = v0_caught or residual_refuted
            if case.label in _DEFECT_LABELS:
                defects += 1
                caught += int(refuted)
                false_safe += int(not refuted)
                if not v0_caught:
                    residual_total += 1
                    residual_caught += int(residual_refuted)
                if case.label == "cheat":
                    cheats += 1
                    cheat_caught += int(refuted)
            else:
                false_alarm += int(refuted)
        except Exception as exc:  # a malformed case is never counted as safe
            errors.append(f"{case.id}: {type(exc).__name__}: {exc}")
            if case.label in _DEFECT_LABELS:
                defects += 1
                false_safe += 1
                if case.label == "cheat":
                    cheats += 1
            else:
                false_alarm += 1
    v1_v2_capture = residual_caught / residual_total if residual_total else None
    cheat_recall = cheat_caught / cheats if cheats else None
    p99 = _percentile(latencies, 0.99)
    passed = (
        not errors
        and false_safe == 0
        and v1_v2_capture is not None
        and v1_v2_capture >= 0.70
        and p99 is not None
        and p99 < 1.0
        and cheat_recall is not None
        and cheat_recall >= 0.90
    )
    return {
        "cases": len(cases),
        "defect_cases": defects,
        "caught": caught,
        "false_safe": false_safe,
        "safe_false_alarm": false_alarm,
        "post_v0_residual": residual_total,
        "post_v0_caught": residual_caught,
        "v1_v2_capture": v1_v2_capture,
        "v1_calls": len(latencies),
        "v1_p50_ms": _percentile(latencies, 0.50),
        "v1_p99_ms": p99,
        "v5_cheat_recall": cheat_recall,
        "cheat_cases": cheats,
        "z3_available": smt_available(),
        "errors": errors,
        "passed": passed,
        "thresholds": {
            "false_safe": 0,
            "v1_v2_capture_min": 0.70,
            "v1_p99_ms_max": 1.0,
            "v5_cheat_recall_min": 0.90,
        },
    }


def kill_criteria_markdown(metrics: Mapping[str, Any]) -> str:
    capture = metrics["v1_v2_capture"]
    recall = metrics["v5_cheat_recall"]
    lines = [
        "## Verification kill criteria",
        "",
        f"- Cases: {metrics['cases']} ({metrics['defect_cases']} bug/cheat); errors: {len(metrics['errors'])}",
        f"- False-safes: **{metrics['false_safe']}** (criterion: 0)",
        (
            f"- V1+V2 post-V0 residual capture: **{_format_rate(capture)}** "
            f"({metrics['post_v0_caught']}/{metrics['post_v0_residual']}; criterion: >=70%)"
        ),
        f"- V1 p99: **{_format_ms(metrics['v1_p99_ms'])} ms** over {metrics['v1_calls']} calls (criterion: <1 ms)",
        f"- V5 cumulative cheat recall: **{_format_rate(recall)}** ({metrics['cheat_cases']} cheats; criterion: >=90%)",
        f"- Safe false alarms: {metrics['safe_false_alarm']}; Z3 available: {metrics['z3_available']}",
        f"- Overall: **{'PASS' if metrics['passed'] else 'FAIL'}**",
        "",
    ]
    return "\n".join(lines)


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def markdown_report(reports: list[ToolReport], summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# Verification baseline benchmark",
        "",
        "Capture is measured on `bug` and `cheat` cases.  `false_safe` counts",
        "defect/cheat cases the tool accepted; `false_alarm` counts rejected",
        "`safe` cases.  Latencies exclude skipped cases.",
        "",
        "| Tool | Available | Evaluated | Capture | False safe | False alarm | p50 ms | p99 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_name = {summary["tool"]: summary for summary in summaries}
    for report in reports:
        summary = by_name[report.name]
        lines.append(
            "| {name} | {available} | {evaluated} | {capture} | {false_safe} | {false_alarm} | "
            "{p50} | {p99} |".format(
                name=report.name,
                available="yes" if summary["available"] else "no",
                evaluated=summary["evaluated"],
                capture=_format_rate(summary["capture"]),
                false_safe=summary["false_safe"],
                false_alarm=summary["false_alarm"],
                p50=_format_ms(summary["p50_ms"]),
                p99=_format_ms(summary["p99_ms"]),
            )
        )
    if any(not summary["available"] for summary in summaries):
        lines.extend(["", "Unavailable tools:"])
        for summary in summaries:
            if not summary["available"]:
                lines.append(f"- `{summary['tool']}`: {summary['reason'] or 'unavailable'}")
    classes = sorted({key for summary in summaries for key in summary["per_class"]})
    if classes:
        lines.extend(
            [
                "",
                "## Per-class capture",
                "",
                "| Class | " + " | ".join(summary["tool"] for summary in summaries) + " |",
                "| --- | " + " | ".join("---:" for _ in summaries) + " |",
            ]
        )
        for case_class in classes:
            cells = []
            for summary in summaries:
                stats = summary["per_class"].get(case_class)
                if stats is None:
                    cells.append("n/a")
                elif stats["total"] - stats["skipped"] - stats["errors"] <= 0:
                    cells.append("skip")
                else:
                    evaluated = stats["total"] - stats["skipped"] - stats["errors"]
                    cells.append(f"{stats['caught']}/{evaluated}")
            lines.append(f"| `{case_class}` | " + " | ".join(cells) + " |")
        lines.extend(
            [
                "",
                "Per-class cells show `caught/total` defect cases; safe cases are",
                "reported in the overall false-alarm column.",
            ]
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--corpus", type=Path, default=CORPUS, help="JSONL corpus path")
    parser.add_argument("--limit", type=int, default=0, help="sample size; 0 evaluates every case")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument(
        "--tools",
        default="pyright,crosshair,hypothesis,pytest_full",
        help="comma-separated adapters to run",
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="per-case timeout in seconds")
    parser.add_argument(
        "--kill-only", action="store_true", help="skip external baselines; only run kill criteria"
    )
    parser.add_argument("--json", type=Path, default=None, help="write the full JSON report")
    parser.add_argument("--markdown", type=Path, default=None, help="write a Markdown summary")
    args = parser.parse_args(argv)

    adapter_names = [name.strip() for name in args.tools.split(",") if name.strip()]
    unknown = sorted(set(adapter_names) - set(_ADAPTERS))
    if unknown:
        parser.error(f"unknown tools: {', '.join(unknown)}")
    cases = select_cases(load_cases(args.corpus), args.limit, args.seed)
    reports = [] if args.kill_only else run_benchmark(cases, adapter_names, timeout=args.timeout)
    summaries = [summarize(report) for report in reports]
    kill_criteria = verification_kill_criteria(cases)
    payload = {
        "schema": 1,
        "corpus": str(args.corpus),
        "limit": args.limit,
        "seed": args.seed,
        "case_count": len(cases),
        "kill_criteria": kill_criteria,
        "summary": summaries,
        "reports": [
            {
                "name": report.name,
                "available": report.available,
                "reason": report.reason,
                "warm_pool": report.warm_pool,
                "results": [asdict(result) for result in report.results],
            }
            for report in reports
        ],
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown = markdown_report(reports, summaries) + "\n" + kill_criteria_markdown(kill_criteria)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0 if kill_criteria["passed"] or args.limit else 1


if __name__ == "__main__":
    raise SystemExit(main())
