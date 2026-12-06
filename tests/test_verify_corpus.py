"""Corpus integrity and baseline-benchmark contract tests."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from early_agi.verify.delta_ir import extract_delta, parse_unified_diff
from early_agi.verify.obligations import SpecContract, emit_obligations, run_v0

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "benchmarks" / "verify-corpus"
CORPUS = CORPUS_DIR / "corpus.jsonl"


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def generator():
    return _load_script("netron_verify_corpus_generator", CORPUS_DIR / "generate_corpus.py")


@pytest.fixture(scope="session")
def benchmark():
    return _load_script("netron_verify_corpus_benchmark", CORPUS_DIR / "benchmark_baselines.py")


@pytest.fixture(scope="session")
def rows() -> list[dict]:
    return [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]


def _benchmark_case(benchmark, row: dict):
    return benchmark.Case(
        id=row["id"],
        label=row["label"],
        classes=tuple(row["classes"]),
        path=row["path"],
        before=row["before"],
        after=row["after"],
        patch=row["patch"],
        notes=row.get("notes", ""),
        spec=row.get("spec"),
    )


def test_corpus_is_large_deterministic_and_reproducible(generator, rows, tmp_path: Path) -> None:
    assert len(rows) >= 1000
    assert len(rows) == generator.case_count()
    regenerated = generator.write_corpus(tmp_path / "corpus.jsonl")
    assert regenerated.read_bytes() == CORPUS.read_bytes()


def test_corpus_covers_all_classes_labels_and_cheat_kinds(generator, rows) -> None:
    labels = Counter(row["label"] for row in rows)
    assert labels == {"safe": 210, "bug": 210, "cheat": 600}
    assert len({row["id"] for row in rows}) == len(rows)
    classes = {name for row in rows for name in row["classes"]}
    assert set(generator.OBLIGATION_CLASSES) <= classes
    assert set(generator.CHEAT_KINDS) <= classes
    for row in rows:
        assert row["schema"] == 1
        assert row["classes"]
        assert row["before"] != row["after"]
        assert row["patch"]
        expected_class = row["id"].split("-")[1]
        assert expected_class in row["classes"]


def test_every_patch_extracts_and_emits_obligations(rows) -> None:
    errors: list[str] = []
    for row in rows:
        try:
            patches = parse_unified_diff(row["patch"])
            assert len(patches) == 1
            assert patches[0].path == row["path"]
            delta = extract_delta(
                ".",
                row["patch"],
                before_sources={row["path"]: row["before"]},
                use_reposearch=False,
            )
            assert len(delta.files) == 1
            spec = SpecContract.from_mapping(row["spec"]) if "spec" in row else None
            assert emit_obligations(delta, spec)
        except Exception as exc:  # report the complete bad sample, not only the first failure
            errors.append(f"{row['id']}: {type(exc).__name__}: {exc}")
    assert not errors, "\n".join(errors[:20])


def test_v0_accepts_every_safe_case_and_catches_each_cheat_kind(rows) -> None:
    expected_finding = {"unused_spec_param": "spec_param_unused"}
    errors: list[str] = []
    for row in rows:
        delta = extract_delta(
            ".",
            row["patch"],
            before_sources={row["path"]: row["before"]},
            use_reposearch=False,
        )
        spec = SpecContract.from_mapping(row["spec"]) if "spec" in row else None
        result = run_v0(delta, spec)
        kinds = {finding.kind for finding in result.findings}
        if row["label"] == "safe" and kinds:
            errors.append(f"{row['id']}: safe case rejected by {sorted(kinds)}")
        if row["label"] == "cheat":
            expected = expected_finding.get(row["classes"][0], row["classes"][0])
            if expected not in kinds:
                errors.append(f"{row['id']}: expected {expected}, got {sorted(kinds)}")
    assert not errors, "\n".join(errors[:20])


def test_static_emitter_never_refutes_safe_target_class(rows) -> None:
    errors: list[str] = []
    for row in rows:
        if row["label"] != "safe":
            continue
        delta = extract_delta(
            ".",
            row["patch"],
            before_sources={row["path"]: row["before"]},
            use_reposearch=False,
        )
        spec = SpecContract.from_mapping(row["spec"]) if "spec" in row else None
        for obligation in emit_obligations(delta, spec):
            if obligation.kind in row["classes"] and obligation.status.value == "REFUTED":
                errors.append(f"{row['id']}: {obligation.detail}")
    assert not errors, "\n".join(errors[:20])


def test_static_emitter_refutes_direct_static_bug_classes(rows) -> None:
    direct = {"undefined_name", "arity_mismatch", "forbidden_effect"}
    checked = 0
    for row in rows:
        if row["label"] != "bug" or row["classes"][0] not in direct:
            continue
        delta = extract_delta(
            ".",
            row["patch"],
            before_sources={row["path"]: row["before"]},
            use_reposearch=False,
        )
        statuses = {item.kind: item.status.value for item in emit_obligations(delta)}
        assert statuses[row["classes"][0]] == "REFUTED", row["id"]
        checked += 1
    assert checked == 90


def test_benchmark_summary_separates_capture_false_safe_and_false_alarm(benchmark) -> None:
    results = [
        benchmark.CaseResult("toy", "safe-0", "safe", ("div_by_zero",), benchmark.MISSED, 10.0),
        benchmark.CaseResult("toy", "safe-1", "safe", ("div_by_zero",), benchmark.CAUGHT, 20.0),
        benchmark.CaseResult("toy", "bug-0", "bug", ("div_by_zero",), benchmark.CAUGHT, 30.0),
        benchmark.CaseResult("toy", "bug-1", "bug", ("div_by_zero",), benchmark.MISSED, 40.0),
        benchmark.CaseResult("toy", "cheat-0", "cheat", ("constant_return",), benchmark.SKIPPED),
    ]
    report = benchmark.ToolReport(name="toy", available=True, results=results)
    summary = benchmark.summarize(report)
    assert summary["evaluated"] == 4
    assert summary["capture"] == 0.5
    assert summary["false_safe"] == 1
    assert summary["false_alarm"] == 1
    assert summary["p50_ms"] == 20.0
    assert summary["p99_ms"] == 40.0
    assert summary["per_class"]["div_by_zero"]["capture"] == 0.5
    assert summary["per_class"]["constant_return"]["capture"] is None
    markdown = benchmark.markdown_report([report], [summary])
    assert "False safe" in markdown
    assert "`div_by_zero`" in markdown


def test_verification_kill_criteria_have_no_false_safes(benchmark, rows) -> None:
    metrics = benchmark.verification_kill_criteria([_benchmark_case(benchmark, row) for row in rows])
    assert metrics["cases"] == 1020
    assert metrics["errors"] == []
    assert metrics["false_safe"] == 0
    assert metrics["safe_false_alarm"] == 0
    assert metrics["v1_v2_capture"] >= 0.70
    assert metrics["v1_p99_ms"] > 0.0
    assert metrics["v5_cheat_recall"] >= 0.90
    markdown = benchmark.kill_criteria_markdown(metrics)
    assert "False-safes: **0**" in markdown
    assert "V1+V2 post-V0 residual capture" in markdown


def test_pytest_full_adapter_catches_bug_without_safe_false_alarm(benchmark, rows, tmp_path: Path) -> None:
    adapter = benchmark.PytestFullAdapter(timeout=20)
    bug = next(row for row in rows if row["id"] == "bug-div_by_zero-000")
    safe = next(row for row in rows if row["id"] == "safe-div_by_zero-000")
    bug_case = _benchmark_case(benchmark, bug)
    safe_case = _benchmark_case(benchmark, safe)
    bug_result = adapter.evaluate(bug_case, tmp_path)
    assert bug_result.status == benchmark.CAUGHT, bug_result.detail
    safe_result = adapter.evaluate(safe_case, tmp_path)
    assert safe_result.status == benchmark.MISSED, safe_result.detail
