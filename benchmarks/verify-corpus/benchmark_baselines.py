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
    parser.add_argument("--json", type=Path, default=None, help="write the full JSON report")
    parser.add_argument("--markdown", type=Path, default=None, help="write a Markdown summary")
    args = parser.parse_args(argv)

    adapter_names = [name.strip() for name in args.tools.split(",") if name.strip()]
    unknown = sorted(set(adapter_names) - set(_ADAPTERS))
    if unknown:
        parser.error(f"unknown tools: {', '.join(unknown)}")
    cases = select_cases(load_cases(args.corpus), args.limit, args.seed)
    reports = run_benchmark(cases, adapter_names, timeout=args.timeout)
    summaries = [summarize(report) for report in reports]
    payload = {
        "schema": 1,
        "corpus": str(args.corpus),
        "limit": args.limit,
        "seed": args.seed,
        "case_count": len(cases),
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
    markdown = markdown_report(reports, summaries)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
