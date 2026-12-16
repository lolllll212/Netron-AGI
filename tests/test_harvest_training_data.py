"""Contract tests for the Track A training-data harvester."""

from __future__ import annotations

import argparse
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


def test_load_real_tasks_can_include_holdout_tasks_for_validation(tmp_path):
    fixture = builtin_fixtures()[0]
    manifest = _write_manifest(
        tmp_path / "manifest.jsonl",
        [
            _fixture_entry(fixture, entry_id="train-1", family="Conflux"),
            _fixture_entry(fixture, entry_id="eval-1", family="Nexus"),
        ],
    )
    tasks, stats, held_out = load_real_tasks(
        manifest,
        holdout_families=["Nexus"],
        include_holdout_tasks=True,
    )
    assert [task.id for task in tasks] == ["real/train-1", "real/eval-1"]
    assert stats["holdout_included"] == 1
    assert stats["tasks_loaded"] == 2
    assert held_out == []

    all_tasks, _, _ = load_real_tasks(
        manifest,
        holdout_families=[],
        include_holdout_tasks=True,
    )
    assert len(all_tasks) == 2


def test_temperature_ramp_and_sibling_profiles_validate_and_cycle():
    assert harvest_mod.parse_temperature_ramp("0.2, 0.7 1.0") == (0.2, 0.7, 1.0)
    assert harvest_mod.parse_temperature_ramp([0.1, 0.5]) == (0.1, 0.5)
    with pytest.raises(ValueError, match="at least one"):
        harvest_mod.parse_temperature_ramp("")
    with pytest.raises(ValueError, match="non-negative"):
        harvest_mod.parse_temperature_ramp("-0.1")
    with pytest.raises(ValueError, match="finite"):
        harvest_mod.parse_temperature_ramp("nan")

    profiles = harvest_mod.build_sibling_profiles(
        siblings=5,
        teacher_siblings=2,
        fast_model="fast",
        deep_model="deep",
        teacher_model="teacher",
        temperature_ramp="0.2,0.8",
    )
    assert [profile.role for profile in profiles] == ["teacher", "teacher", "fast", "fast", "fast"]
    assert [profile.primary_model for profile in profiles] == [
        "teacher",
        "teacher",
        "fast",
        "fast",
        "fast",
    ]
    assert [profile.escalation_model for profile in profiles] == [
        "teacher",
        "teacher",
        "deep",
        "deep",
        "deep",
    ]
    assert [profile.temperature for profile in profiles] == [0.2, 0.8, 0.2, 0.8, 0.2]

    with pytest.raises(ValueError, match="teacher-model"):
        harvest_mod.build_sibling_profiles(
            siblings=4,
            teacher_siblings=1,
            fast_model="fast",
            deep_model="deep",
            teacher_model=None,
        )
    with pytest.raises(ValueError, match="less than"):
        harvest_mod.build_sibling_profiles(
            siblings=4,
            teacher_siblings=4,
            fast_model="fast",
            deep_model="deep",
            teacher_model="teacher",
        )
    with pytest.raises(ValueError, match="non-negative"):
        harvest_mod.build_sibling_profiles(
            siblings=4,
            teacher_siblings=-1,
            fast_model="fast",
            deep_model="deep",
            teacher_model="teacher",
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        harvest_mod._temperature_ramp_from_args(
            argparse.Namespace(temperature=0.5, temperature_ramp="0.2,0.7")
        )


def test_validate_pricing_coverage_fails_closed_for_active_models():
    harvest_mod.validate_pricing_coverage({}, ["fast", "deep"])
    harvest_mod.validate_pricing_coverage(
        {"fast": {"input": 1, "output": 1}, "deep": {"input": 1, "output": 1}},
        ["fast", "deep"],
    )
    with pytest.raises(ValueError, match="missing active model"):
        harvest_mod.validate_pricing_coverage(
            {"fast": {"input": 1, "output": 1}},
            ["fast", "deep", "teacher"],
        )
    with pytest.raises(ValueError, match="max-cost-usd"):
        harvest_mod.validate_pricing_coverage({}, ["fast", "deep"], max_cost_usd=1.0)
    with pytest.raises(ValueError, match="teacher"):
        harvest_mod.validate_pricing_coverage(
            {"fast": {"input": 1, "output": 1}, "deep": {"input": 1, "output": 1}},
            ["fast", "deep", "teacher"],
            max_cost_usd=1.0,
        )


def test_replay_mixed_teacher_fast_records_profiles_and_exact_dpo_pairs(tmp_path):
    fixture = builtin_fixtures()[0]
    workdir = tmp_path / "mixed"
    code = main(
        [
            "--router",
            "replay",
            "--sources",
            "fixtures",
            "--limit",
            "1",
            "--siblings",
            "4",
            "--teacher-siblings",
            "1",
            "--teacher-model",
            "teacher-model",
            "--temperature-ramp",
            "0.2, 0.9",
            "--workdir",
            str(workdir),
        ]
    )
    assert code == 0
    summary = json.loads((workdir / "summary.json").read_text(encoding="utf-8"))
    assert summary["teacher_siblings"] == 1
    assert summary["temperature_ramp"] == [0.2, 0.9]
    assert [profile["role"] for profile in summary["profiles"]] == [
        "teacher",
        "fast",
        "fast",
        "fast",
    ]
    siblings = summary["tasks"][0]["siblings"]
    assert [entry["role"] for entry in siblings] == ["teacher", "fast", "fast", "fast"]
    assert [entry["temperature"] for entry in siblings] == [0.2, 0.9, 0.2, 0.9]
    assert siblings[0]["primary_model"] == "teacher-model"
    assert siblings[0]["escalation_model"] == "teacher-model"
    assert siblings[1]["primary_model"] == "replay-fast"
    assert siblings[1]["escalation_model"] == "replay-deep"
    fixed_name = fixture.candidates[fixture.fix_index].name
    assert siblings[0]["candidate"] == fixed_name
    assert all(entry["candidate"] != fixed_name for entry in siblings[1:])
    assert siblings[0]["usage"]["prompt_tokens"] > 0
    assert summary["usage"]["siblings"] == 4
    assert summary["usage"]["cost_status"] == "known"
    assert summary["usage"]["cost_usd"] == 0.0
    assert "teacher-model" in summary["usage"]["by_model"]
    assert "cached_hit_rate" in summary["usage"]

    dpo_rows = [
        json.loads(line)
        for line in (workdir / "dpo.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert dpo_rows
    assert all(row["prefix_sha256"] for row in dpo_rows)
    assert all(row["chosen_action"] != row["rejected_action"] for row in dpo_rows)


def test_harvest_live_settings_and_router_apply_sibling_models_and_temperatures(tmp_path, monkeypatch):
    pricing = tmp_path / "prices.json"
    pricing.write_text(
        json.dumps(
            {
                "fast-model": {"input": 1.0, "output": 2.0, "cached_input": 0.5},
                "deep-model": {"input": 3.0, "output": 4.0, "cached_input": 1.5},
                "teacher-model": {"input": 5.0, "output": 6.0, "cached_input": 2.5},
            }
        ),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        router="openai",
        base_url="http://127.0.0.1:9/v1",
        fast_model="fast-model",
        deep_model="deep-model",
        teacher_model="teacher-model",
        teacher_siblings=1,
        siblings=4,
        api_key_env=None,
        pricing_file=str(pricing),
        max_cost_usd=10.0,
        temperature=None,
        temperature_ramp="0.3,0.8",
        timeout=5.0,
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("EARLY_AGI_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    live = harvest_mod._resolve_live_settings(args)
    assert live["teacher_model"] == "teacher-model"
    assert [profile.role for profile in live["profiles"]] == ["teacher", "fast", "fast", "fast"]
    assert [profile.temperature for profile in live["profiles"]] == [0.3, 0.8, 0.3, 0.8]

    teacher_router, teacher_settings = harvest_mod._build_live_router(
        args,
        live,
        profile=live["profiles"][0],
        max_tokens=1000,
        max_requests=10,
        max_cost_usd=10.0,
        structured_output=True,
        max_root_cause_chars=800,
    )
    assert teacher_router.dual.fast.model == "teacher-model"
    assert teacher_router.dual.deep.model == "teacher-model"
    assert teacher_router.dual.fast.temperature == pytest.approx(0.3)
    assert teacher_router.dual.deep.temperature == pytest.approx(0.3)
    assert teacher_router.accounting.models == ("teacher-model",)
    assert teacher_settings.fast_model == "teacher-model"

    fast_router, fast_settings = harvest_mod._build_live_router(
        args,
        live,
        profile=live["profiles"][1],
        max_tokens=1000,
        max_requests=10,
        max_cost_usd=10.0,
        structured_output=True,
        max_root_cause_chars=800,
    )
    assert fast_router.dual.fast.model == "fast-model"
    assert fast_router.dual.deep.model == "deep-model"
    assert fast_router.dual.fast.temperature == pytest.approx(0.8)
    assert fast_router.dual.deep.temperature == pytest.approx(0.8)
    assert fast_router.accounting.models == ("fast-model", "deep-model")
    assert fast_settings.deep_model == "deep-model"

    args.pricing_file = str(tmp_path / "incomplete.json")
    (tmp_path / "incomplete.json").write_text(
        json.dumps({"fast-model": {"input": 1, "output": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing active model"):
        harvest_mod._resolve_live_settings(args)


def test_replay_requires_explicit_teacher_model_and_validates_ramp_or_teacher_count(tmp_path, capsys):
    base = [
        "--router",
        "replay",
        "--sources",
        "fixtures",
        "--limit",
        "1",
        "--siblings",
        "4",
        "--workdir",
        str(tmp_path / "out"),
    ]
    with pytest.raises(SystemExit):
        main([*base, "--teacher-siblings", "1"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main([*base, "--teacher-siblings", "4", "--teacher-model", "teacher"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main([*base, "--temperature", "0.2", "--temperature-ramp", "0.2,0.7"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main([*base, "--temperature-ramp", "not-a-number"])
    capsys.readouterr()


def test_usage_helpers_aggregate_cache_hits_and_fail_closed_cost():
    usage = harvest_mod.summarize_usage(
        [
            {
                "model": "m",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 40},
                    "completion_tokens_details": {"reasoning_tokens": 2},
                },
            },
            {
                "model": "m",
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 10},
                },
            },
        ]
    )
    assert usage["prompt_tokens"] == 150
    assert usage["cached_tokens"] == 50
    assert usage["cached_hit_rate"] == pytest.approx(1 / 3)
    assert usage["by_model"]["m"]["total_tokens"] == 165
    aggregate = harvest_mod.aggregate_sibling_usage(
        [
            {
                "requests": 2,
                "cost_usd": 0.25,
                "cost_status": "known",
                "usage": usage,
            },
            {
                "requests": 1,
                "cost_usd": None,
                "cost_status": "unknown",
                "usage": harvest_mod.summarize_usage([]),
            },
        ]
    )
    assert aggregate["requests"] == 3
    assert aggregate["cached_hit_rate"] == pytest.approx(1 / 3)
    assert aggregate["cost_usd"] is None
    assert aggregate["cost_status"] == "unknown"
    assert aggregate["known_cost_subtotal_usd"] == pytest.approx(0.25)
