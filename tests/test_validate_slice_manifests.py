"""Contract tests for the Track A slice-manifest dry-run validator."""

from __future__ import annotations

import json

import pytest
from tools import validate_slice_manifests as validate_mod
from tools.validate_slice_manifests import main


def _entry(entry_id, family, test_source, *, editable=("target.py",), test_targets=("test_target.py",)):
    files = {"target.py": "value = 1\n", "test_target.py": test_source}
    entry = {
        "id": entry_id,
        "repo_family": family,
        "prompt": "Fix target.py so test_target.py passes.",
        "files": files,
    }
    if editable is not None:
        entry["editable_paths"] = list(editable)
    if test_targets is not None:
        entry["test_targets"] = list(test_targets)
    return entry


def _write_manifest(path, entries):
    path.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
    )
    return path


FAILING_TEST = "def test_target():\n    assert False, 'baseline failure'\n"
PASSING_TEST = "def test_target():\n    assert True\n"
COLLECTION_ERROR = "import definitely_missing_slice_module\n\ndef test_target():\n    assert True\n"


def test_validator_accepts_reproduced_failures_and_verifies_holdout(tmp_path, capsys):
    manifest = _write_manifest(
        tmp_path / "slices.jsonl",
        [
            _entry("train-slice", "Conflux", FAILING_TEST),
            _entry("eval-slice", "Nexus", FAILING_TEST),
        ],
    )
    workdir = tmp_path / "validation"
    code = main(
        [
            "--manifest",
            str(manifest),
            "--holdout-family",
            "Nexus",
            "--workdir",
            str(workdir),
        ]
    )
    assert code == 0
    report = json.loads((workdir / "validation.json").read_text(encoding="utf-8"))
    assert report["valid"] is True
    assert [item["id"] for item in report["slices"]] == ["train-slice", "eval-slice"]
    assert all(item["valid"] for item in report["slices"])
    assert all(item["returncode"] == 1 for item in report["slices"])
    assert report["slices"][0]["failed_tests"] == ["test_target.py::test_target"]
    assert report["holdout_check"]["checked"] is True
    assert report["holdout_check"]["ok"] is True
    assert report["holdout_check"]["excluded_ids"] == ["eval-slice"]
    assert report["holdout_check"]["filtered_task_count"] == 1
    assert "slices" in json.loads(capsys.readouterr().out)


def test_validator_rejects_passing_baseline_and_collection_errors(tmp_path):
    manifest = _write_manifest(
        tmp_path / "passing.jsonl",
        [_entry("passing-slice", "Conflux", PASSING_TEST)],
    )
    workdir = tmp_path / "passing-out"
    assert main(["--manifest", str(manifest), "--workdir", str(workdir)]) == 1
    report = json.loads((workdir / "validation.json").read_text(encoding="utf-8"))
    assert report["valid"] is False
    assert "expected 1" in report["errors"][0]

    manifest = _write_manifest(
        tmp_path / "collection.jsonl",
        [_entry("collection-slice", "Conflux", COLLECTION_ERROR)],
    )
    workdir = tmp_path / "collection-out"
    assert main(["--manifest", str(manifest), "--workdir", str(workdir)]) == 1
    report = json.loads((workdir / "validation.json").read_text(encoding="utf-8"))
    assert report["valid"] is False
    assert "collection error" in report["slices"][0]["reason"]


def test_validator_requires_nonempty_editable_paths_and_test_targets(tmp_path):
    manifest = _write_manifest(
        tmp_path / "missing.jsonl",
        [
            _entry(
                "missing-fields",
                "Conflux",
                FAILING_TEST,
                editable=(),
                test_targets=(),
            )
        ],
    )
    workdir = tmp_path / "missing-out"
    assert main(["--manifest", str(manifest), "--workdir", str(workdir)]) == 1
    report = json.loads((workdir / "validation.json").read_text(encoding="utf-8"))
    assert report["valid"] is False
    assert "editable_paths must be non-empty" in report["slices"][0]["reason"]
    assert "test_targets must be non-empty" in report["slices"][0]["reason"]


def test_validator_rejects_holdout_family_that_matches_nothing(tmp_path):
    manifest = _write_manifest(
        tmp_path / "slices.jsonl",
        [_entry("train-slice", "Conflux", FAILING_TEST)],
    )
    workdir = tmp_path / "holdout-out"
    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--holdout-family",
                "Nexus",
                "--workdir",
                str(workdir),
            ]
        )
        == 1
    )
    report = json.loads((workdir / "validation.json").read_text(encoding="utf-8"))
    assert report["valid"] is False
    assert report["holdout_check"]["ok"] is False
    assert any("matches no manifest entries" in error for error in report["errors"])


def test_pytest_result_checker_rejects_errors_and_accepts_target_failure():
    valid, failed, reason = validate_mod._check_pytest_result(
        1,
        "1 failed, 2 passed in 0.10s\nFAILED tests/test_a.py::test_b - assert False\n",
        "",
        ["tests/test_a.py"],
    )
    assert valid is True
    assert failed == ["tests/test_a.py::test_b"]
    assert reason is None

    valid, _, reason = validate_mod._check_pytest_result(
        1,
        "1 failed, 1 error in 0.10s\nFAILED tests/test_a.py::test_b - assert False\n",
        "",
        ["tests/test_a.py"],
    )
    assert valid is False
    assert "errors" in reason

    valid, _, reason = validate_mod._check_pytest_result(
        1,
        "1 failed in 0.10s\nFAILED tests/test_b.py::test_b - assert False\n",
        "",
        ["tests/test_a.py"],
    )
    assert valid is False
    assert "declared test target" in reason

    valid, _, reason = validate_mod._check_pytest_result(
        5,
        "no tests ran in 0.01s\n",
        "",
        ["tests/test_a.py"],
    )
    assert valid is False
    assert "no tests" in reason


def test_validator_returns_two_on_unreadable_manifest(tmp_path):
    assert main(["--manifest", str(tmp_path / "absent.jsonl"), "--workdir", str(tmp_path / "out")]) == 2


@pytest.mark.parametrize("bad_timeout", [0.0, -1.0])
def test_validator_rejects_nonpositive_timeout(tmp_path, bad_timeout):
    with pytest.raises(SystemExit):
        main(
            [
                "--manifest",
                str(tmp_path / "manifest.jsonl"),
                "--workdir",
                str(tmp_path / "out"),
                "--timeout",
                str(bad_timeout),
            ]
        )
