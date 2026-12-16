"""Contract tests for the Track A training-data harvester."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from tools import harvest_training_data as harvest_mod
from tools.harvest_training_data import (
    MAX_SIBLINGS,
    MIN_SIBLINGS,
    _git_archive_files,
    _read_workspace_files,
    load_corpus_tasks,
    load_fixture_tasks,
    load_real_tasks,
    main,
)

from early_agi.bench.fixtures import builtin_fixtures


def _write_manifest(path, entries):
    path.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
    )
    return path


def _fixture_entry(fixture, *, entry_id, family):
    return {
        "id": entry_id,
        "repo_family": family,
        "prompt": fixture.task,
        "files": dict(fixture.files),
        "editable_paths": list(fixture.editable_paths),
        "test_targets": list(fixture.test_targets),
        "fix_index": fixture.fix_index,
        "candidates": [
            {
                "name": candidate.name,
                "rationale": candidate.rationale,
                "edits": [{"path": edit.path, "content": edit.content} for edit in candidate.edits],
            }
            for candidate in fixture.candidates
        ],
    }


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )


def test_fixture_and_corpus_sources_load_bounded_unique_tasks():
    tasks, stats = load_fixture_tasks()
    ids = [task.id for task in tasks]
    assert len(ids) == len(set(ids))
    assert stats["base_pack"] == 3
    assert stats["perturbations"] == stats["base_pack"] + stats["hard_pack"] + stats["tangled_pack"]
    assert all(task.candidates for task in tasks)
    for task in tasks:
        fix_index = task.metadata["fix_index"]
        assert 0 <= fix_index < len(task.candidates)

    corpus_tasks, corpus_stats = load_corpus_tasks()
    assert len(corpus_tasks) == 610
    assert corpus_stats["rows_seen"] == 1020
    assert corpus_stats["skipped_label_safe"] == 210
    assert corpus_stats["skipped_class"] == 200
    limited_tasks, _ = load_corpus_tasks(limit=5)
    assert len(limited_tasks) == 5
    for task in limited_tasks:
        assert task.source == "verify-corpus"
        assert task.metadata["fix_index"] == 0
        assert task.candidates[0].name == "restore_safe_version"
        test_path, test_source = task.files[-1]
        assert test_path.startswith("tests/test_corpus_")
        assert "_outcome(module.f, *" in test_source
        assert any(candidate.name.startswith("rejected_repair_") for candidate in task.candidates)


def test_real_manifest_holdout_is_case_insensitive_and_files_workspace_and_archive_load(tmp_path):
    fixture = builtin_fixtures()[0]
    manifest = _write_manifest(
        tmp_path / "manifest.jsonl",
        [
            _fixture_entry(fixture, entry_id="train-1", family="Conflux"),
            _fixture_entry(fixture, entry_id="eval-1", family="Nexus"),
        ],
    )
    tasks, stats, held_out = load_real_tasks(manifest, holdout_families=[" nexus "])
    assert [task.id for task in tasks] == ["real/train-1"]
    assert stats["holdout_excluded"] == 1
    assert stats["tasks_loaded"] == 1
    assert held_out == ["eval-1"]
    assert tasks[0].family == "Conflux"

    with pytest.raises(ValueError, match="holdout-family"):
        load_real_tasks(manifest, holdout_families=[])

    workspace = tmp_path / "ws"
    (workspace / "pkg").mkdir(parents=True)
    (workspace / "pkg" / "a.py").write_bytes(b"def f():\n    return 1\n")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "HEAD").write_bytes(b"ignored")
    workspace_manifest = _write_manifest(
        tmp_path / "workspace.jsonl",
        [
            {
                "id": "workspace-1",
                "repo_family": "Conflux",
                "prompt": "Fix pkg/a.py",
                "workspace": "ws",
            }
        ],
    )
    workspace_tasks, _, _ = load_real_tasks(workspace_manifest, holdout_families=["Nexus"])
    assert dict(workspace_tasks[0].files) == {"pkg/a.py": b"def f():\n    return 1\n"}
    assert _read_workspace_files(workspace) == (("pkg/a.py", b"def f():\n    return 1\n"),)

    if shutil.which("git"):
        repo = tmp_path / "repo"
        (repo / "pkg").mkdir(parents=True)
        (repo / ".github").mkdir()
        (repo / "pkg" / "a.py").write_bytes(b"value = 1\n")
        (repo / ".github" / "ci.yml").write_bytes(b"name: ci\n")
        _git(repo, "init")
        _git(repo, "config", "core.autocrlf", "false")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "Test")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "fixture")
        archived = dict(_git_archive_files(repo, "HEAD"))
        assert archived["pkg/a.py"] == b"value = 1\n"
        assert archived[".github/ci.yml"] == b"name: ci\n"
        scoped = dict(_git_archive_files(repo, "HEAD", subdir="pkg"))
        assert scoped == {"a.py": b"value = 1\n"}


def test_harvest_rejects_invalid_siblings_and_requires_holdout_for_real_sources(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--siblings", str(MIN_SIBLINGS - 1)])
    with pytest.raises(SystemExit):
        main(["--siblings", str(MAX_SIBLINGS + 1)])

    manifest = _write_manifest(
        tmp_path / "manifest.jsonl",
        [
            {
                "id": "slice-1",
                "repo_family": "Conflux",
                "prompt": "Fix src/a.py",
                "files": {"src/a.py": "def f():\n    return 1\n"},
            }
        ],
    )
    assert (
        main(
            [
                "--router",
                "replay",
                "--sources",
                "real",
                "--manifest",
                str(manifest),
                "--workdir",
                str(tmp_path / "out"),
            ]
        )
        == 2
    )
    assert "holdout-family" in capsys.readouterr().err


def test_replay_harvest_exports_verified_deduped_sft_and_dpo_with_holdout(tmp_path):
    fixture = builtin_fixtures()[0]
    holdout_fixture = builtin_fixtures()[1]
    manifest = _write_manifest(
        tmp_path / "manifest.jsonl",
        [
            _fixture_entry(fixture, entry_id="train-slice", family="Conflux"),
            _fixture_entry(holdout_fixture, entry_id="holdout-slice", family="Nexus"),
        ],
    )
    workdir = tmp_path / "out"
    code = main(
        [
            "--router",
            "replay",
            "--sources",
            "real",
            "--manifest",
            str(manifest),
            "--holdout-family",
            "Nexus",
            "--siblings",
            "4",
            "--workdir",
            str(workdir),
        ]
    )
    assert code == 0
    summary = json.loads((workdir / "summary.json").read_text(encoding="utf-8"))
    assert summary["task_count"] == 1
    assert summary["holdout_excluded_count"] == 1
    assert summary["holdout_excluded_ids"] == ["holdout-slice"]
    assert summary["solves"]["total"] == 4
    assert summary["solves"]["success"] >= 1
    assert summary["telemetry"]["duplicate_model_steps"] >= 1
    assert summary["prefixes"]["tasks_checked"] == 1
    assert summary["prefixes"]["identical_initial_prefixes"] == 1
    assert summary["prefixes"]["mismatches"] == []
    assert summary["export"]["sft_episodes"] >= 1
    assert summary["export"]["dpo_pairs"] >= 1
    assert summary["dataset_checks"]["sft_duplicates"] == 0
    assert summary["dataset_checks"]["dpo_duplicates"] == 0
    assert summary["dataset_checks"]["prefixes_verified"] == (
        summary["dataset_checks"]["sft_records"] + summary["dataset_checks"]["dpo_records"]
    )
    assert [task["id"] for task in summary["tasks"]] == ["real/train-slice"]

    sft_rows = [
        json.loads(line)
        for line in (workdir / "sft.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_rows = [
        json.loads(line)
        for line in (workdir / "dpo.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all("holdout" not in row.get("run_id", "") for row in sft_rows)
    assert all(row["prefix_sha256"] for row in sft_rows)
    assert all(row["prefix_sha256"] for row in dpo_rows)
    assert all(row["chosen_action"] != row["rejected_action"] for row in dpo_rows)


def test_deterministic_pytest_output_strips_timing_and_restores(monkeypatch):
    from early_agi.solve import tools as solve_tools

    calls = []

    def fake_run_pytest(*args, **kwargs):
        calls.append((args, kwargs))
        return {"passed": False, "stdout": "2 failed in 0.18s\n", "stderr": ""}

    monkeypatch.setattr(solve_tools, "run_pytest", fake_run_pytest)
    with harvest_mod._deterministic_pytest_output():
        result = solve_tools.run_pytest("repo")
    assert result["stdout"] == "2 failed in 0.00s\n"
    assert solve_tools.run_pytest is fake_run_pytest
    assert calls == [(("repo",), {})]
