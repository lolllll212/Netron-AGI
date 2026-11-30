"""Zero-provider-call tests for deep-only races and perturbed evaluation."""

import io
import json
from unittest.mock import patch

import pytest

from early_agi.bench.fixtures import perturb_fixture
from early_agi.bench.gates import apply_edits, evaluate_baseline_gates, write_workspace
from early_agi.bench.live_eval import evaluation_pack, run_live_evaluation
from early_agi.bench.live_memory import mera_path, structural_signature
from early_agi.core.cold_sink import ColdSink
from early_agi.memory.mera_graph import MeraGraph


def reply(candidate):
    return io.BytesIO(
        json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"edits": [{"path": e.path, "content": e.content} for e in candidate.edits]}
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 100},
            }
        ).encode()
    )


@pytest.mark.parametrize("fixture", evaluation_pack(), ids=lambda f: f.id)
def test_perturbation_preserves_bug_and_reference_solution(fixture, tmp_path):
    perturbed = perturb_fixture(fixture)
    assert perturbed == perturb_fixture(fixture)
    assert fixture.id != perturbed.id
    assert fixture.file_map != perturbed.file_map
    assert fixture.editable_paths == perturbed.editable_paths
    write_workspace(perturbed, tmp_path)
    assert not evaluate_baseline_gates(tmp_path, perturbed.test_targets, timeout_s=30).passed
    assert perturbed.test_targets == fixture.test_targets
    assert perturbed.task == fixture.task
    import ast

    for path in fixture.test_targets:
        original = list(ast.walk(ast.parse(fixture.file_map[path])))
        changed = list(ast.walk(ast.parse(perturbed.file_map[path])))
        assert [type(n) for n in original] == [type(n) for n in changed]
        assert [n.value for n in original if isinstance(n, ast.Constant)] == [
            n.value for n in changed if isinstance(n, ast.Constant)
        ]
    apply_edits(tmp_path, fixture.fix_candidate.edits, allowed_paths=perturbed.editable_paths)
    assert not evaluate_baseline_gates(tmp_path, perturbed.test_targets, timeout_s=30).passed
    apply_edits(tmp_path, perturbed.fix_candidate.edits, allowed_paths=perturbed.editable_paths)
    assert evaluate_baseline_gates(tmp_path, perturbed.test_targets, timeout_s=30).passed


def test_deep_success_is_sequential_and_matches_plastic(tmp_path):
    fixture = evaluation_pack()[-1]
    calls = []

    def http(req, **kwargs):
        payload = json.loads(req.data)
        calls.append(payload)
        return reply(fixture.fix_candidate if payload["model"] == "deep" else fixture.candidates[0])

    with patch("urllib.request.urlopen", side_effect=http), patch("time.sleep"):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="weak",
            deep_model="deep",
            fixtures=[fixture],
            arms=["netron_plastic", "netron_race"],
            passes=1,
            lineage_path=tmp_path / "lineage.sqlite3",
        )
    plastic, race = (report["arms"][n] for n in ("netron_plastic", "netron_race"))
    assert race["races"] == 0
    assert plastic["requests_sent"] == race["requests_sent"] == 3
    assert plastic["tokens"] == race["tokens"]
    assert [p["model"] for p in calls] == ["weak", "weak", "deep"] * 2


def test_deep_stall_race_has_distinct_prompts_and_durable_lineage(tmp_path):
    fixture = evaluation_pack()[-1]
    import threading

    barrier = threading.Barrier(2)
    calls = []

    def http(req, **kwargs):
        payload = json.loads(req.data)
        task = json.loads(payload["messages"][-1]["content"])["task"]
        calls.append((payload["model"], task))
        if "Coordinate strategy" in task:
            barrier.wait(timeout=10)  # actual two-worker overlap, not a thread smoke
        return reply(fixture.fix_candidate if "boundary-invariant-first" in task else fixture.candidates[0])

    path = tmp_path / "lineage.sqlite3"
    with patch("urllib.request.urlopen", side_effect=http), patch("time.sleep"):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="weak",
            deep_model="deep",
            fixtures=[fixture],
            arms=["netron_race"],
            passes=1,
            k=6,
            lineage_path=path,
        )
    arm = report["arms"]["netron_race"]
    assert arm["races"] == 1 and arm["tasks"][0]["success"], report
    assert [m for m, _ in calls] == ["weak", "weak", "deep", "deep", "deep", "deep"]
    event = next(a["race"] for a in arm["tasks"][0]["attempts"] if "race" in a)
    assert len({b["strategy"] for b in event["branches"]}) == 2
    assert all(c.strip() for b in event["branches"] for c in b["constraints"])
    lineage = event["lineage"]
    with ColdSink(path) as sink, MeraGraph(sink, mera_path(path)) as graph:
        assert len(sink.records(kinds=("live_race_branch",))) == 2
        assert all(lease["status"] != "ACTIVE" for lease in sink.leases())
        assert len(graph.edges(relation="SUPERSEDED")) == 1
        assert len(graph.edges(relation="MERGED")) == 1
        assert sink.get(lineage["winner_hash"], verify=True)
        assert len(graph.nodes(kind="live_race_branch", latest_only=False)) == 2
        assert len(graph.nodes(kind="live_race_branch")) == 1


def test_perturbed_pass_is_not_exact_reflex_and_records_guidance(tmp_path):
    fixture = evaluation_pack()[0]
    perturbed = perturb_fixture(fixture)

    def http(req, **kwargs):
        payload = json.loads(json.loads(req.data)["messages"][-1]["content"])
        changed = any("def p2_" in source for source in payload["files"].values())
        return reply(perturbed.fix_candidate if changed else fixture.fix_candidate)

    with patch("urllib.request.urlopen", side_effect=http), patch("time.sleep"):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="weak",
            deep_model="deep",
            fixtures=[fixture],
            arms=["baseline", "netron_plastic", "netron_race"],
            pass2_mode="perturbed",
            lineage_path=tmp_path / "lineage.sqlite3",
        )
    assert report["status"] == "completed", report
    for name, arm in report["arms"].items():
        first, second = arm["tasks"]
        assert first["regime"] == "cold_start"
        assert second["regime"] == "perturbed_transfer_trial"
        assert second["success"] and not second["reflex_hit"], second
        assert arm["second_pass_tokens"] > 0
        if name != "baseline":
            assert second["structural_guidance"] is not None
        else:
            assert second["structural_guidance"] is None


def test_reflex_governance_probe_flag_is_false():
    from early_agi.bench.metrics import score_live_task

    result = score_live_task(
        {
            "attempts": [
                {
                    "reflex": True,
                    "preflight_probe": True,
                    "governance": {"preflight_probe": True},
                    "gates": {},
                    "cost": {},
                }
            ]
        }
    )
    assert result["attempts"][0]["governance"]["preflight_probe"] is False


def test_all_failed_race_closes_leases_and_preserves_pruned_nodes(tmp_path):
    from early_agi.bench.live_memory import archive_race

    path = tmp_path / "failed.sqlite3"
    branches = [{"eta_cog": 0, "passed": False, "constraints": ["assert invariant"]}] * 2
    receipt = archive_race(path, run_id="failed", branches=branches, winner=None, trigger={"attempt": 4})
    assert receipt["winner_hash"] is None
    with ColdSink(path) as sink, MeraGraph(sink, mera_path(path)) as graph:
        assert all(lease["status"] == "PRUNED" for lease in sink.leases())
        assert len(graph.edges(relation="PRUNED")) == 2
        assert len(sink.records(kinds=("live_race_branch",))) == 2


def test_cli_rejects_live_only_perturbation_on_default_offline_path():
    from early_agi.bench.cli import main

    with pytest.raises(SystemExit):
        main(["--pass2-mode", "perturbed"])


def test_all_eight_perturbed_queries_retrieve_parent_or_isomorphic_family(tmp_path):
    """No identity/test leakage can distinguish the three isomorphic hard repos."""
    path = tmp_path / "patterns.sqlite3"
    signatures = {}
    with ColdSink(path) as sink, MeraGraph(sink, tmp_path / "patterns.mera.sqlite3") as graph:
        for index, fixture in enumerate(evaluation_pack()):
            root = tmp_path / f"original-{index}"
            write_workspace(fixture, root)
            signature = structural_signature(graph, root)
            signatures[fixture.id] = signature
            graph.register_analogy(fixture.id, signature, "learned scope", {"source_fixture": fixture.id})
    # Includes persisted round-trip and deduplication of MERA automatic aliases.
    with ColdSink(path) as sink, MeraGraph(sink, tmp_path / "patterns.mera.sqlite3") as graph:
        for index, fixture in enumerate(evaluation_pack()):
            root = tmp_path / f"perturbed-{index}"
            write_workspace(perturb_fixture(fixture), root)
            # Hidden assertions must have no effect on structural matching.
            (root / fixture.test_targets[0]).write_text("raise RuntimeError('not retrieval input')")
            signature = structural_signature(graph, root)
            matches = graph.rank_analogies(signature, min_similarity=-1)
            assert len(matches) == 8
            expected = {name for name, stored in signatures.items() if stored == signatures[fixture.id]}
            tied_top1 = {m.pattern_id for m in matches if m.similarity >= matches[0].similarity - 1e-6}
            assert fixture.id in tied_top1
            assert tied_top1 == expected
            assert matches[0].similarity > 0.85
            assert all(m.similarity < 0.5 for m in matches if m.pattern_id not in expected)
            if len(expected) == 1:
                assert matches[0].pattern_id == fixture.id


def test_shape_features_ignore_arbitrary_module_and_symbol_spelling(tmp_path):
    with ColdSink(":memory:") as sink, MeraGraph(sink) as graph:
        one, two = tmp_path / "one", tmp_path / "two"
        one.mkdir()
        two.mkdir()
        (one / "alpha.py").write_text("def foo(x):\n    value = x + 1\n    return value\n")
        (two / "renamed.py").write_text("def bar(y):\n    result = y + 1\n    return result\n")
        assert structural_signature(graph, one) == structural_signature(graph, two)


def test_ambiguous_hard_family_does_not_inject_wrong_module_advice(tmp_path):
    fixtures = evaluation_pack()[-3:]

    def http(req, **kwargs):
        payload = json.loads(json.loads(req.data)["messages"][-1]["content"])
        fixture = next(f for f in fixtures if f.editable_paths[0] in payload["files"])
        changed = any("def p2_" in source for source in payload["files"].values())
        return reply((perturb_fixture(fixture) if changed else fixture).fix_candidate)

    with patch("urllib.request.urlopen", side_effect=http), patch("time.sleep"):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="weak",
            deep_model="deep",
            fixtures=fixtures,
            arms=["netron_plastic"],
            pass2_mode="perturbed",
            lineage_path=tmp_path / "lineage.sqlite3",
        )
    arm = report["arms"]["netron_plastic"]
    assert report["status"] == "completed", report
    for task in arm["tasks"][3:]:
        assert task["success"], task
        assert task["structural_guidance_ambiguous"]
        assert task["structural_guidance"] is None
        assert len(task["structural_guidance_candidates"]) == 3


def test_solve_rates_are_explicit_and_no_second_pass_is_null():
    from early_agi.bench.metrics import live_efficiency_summary

    tasks = [
        {"first_seen": True, "success": True, "eta_cog": 1},
        {"first_seen": True, "success": True, "eta_cog": 1},
        {"first_seen": False, "success": True, "eta_cog": 1},
        {"first_seen": False, "success": False, "eta_cog": 0},
    ]
    summary = live_efficiency_summary(tasks)
    assert summary["first_pass_solve_rate"] == 1
    assert summary["second_pass_solve_rate"] == 0.5
    assert summary["overall_solve_rate"] == 0.75
    assert live_efficiency_summary(tasks[:2])["second_pass_solve_rate"] is None
    assert live_efficiency_summary([])["overall_solve_rate"] is None


def test_lineage_memory_paths_have_one_sqlite_suffix(tmp_path):
    import re

    fixture = evaluation_pack()[0]
    with (
        patch("urllib.request.urlopen", side_effect=lambda *a, **kw: reply(fixture.fix_candidate)),
        patch("time.sleep"),
    ):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="weak",
            deep_model="deep",
            fixtures=[fixture],
            arms=["baseline"],
            passes=1,
            lineage_path=tmp_path / "phase5-lineage.sqlite3",
        )
    arm = report["arms"]["baseline"]
    assert arm["solve_rate"] == arm["first_pass_solve_rate"] == arm["overall_solve_rate"] == 1
    from pathlib import Path

    assert re.fullmatch(
        r"phase5-lineage\.baseline\.[0-9a-f]{32}\.sqlite3", Path(arm["memory_sink_path"]).name
    )
    assert arm["memory_mera_path"] == str(mera_path(arm["memory_sink_path"]))
    assert ".sqlite3." not in arm["memory_mera_path"]
    assert Path(arm["memory_mera_path"]).is_file()


@pytest.mark.parametrize("malformed", [{"edits": [{}]}, {"rationale": "no edits"}])
def test_schema_rejection_keeps_usage_and_escalates_on_third_turn(tmp_path, malformed):
    fixture = evaluation_pack()[-1]
    calls = []

    def http(req, **kwargs):
        payload = json.loads(req.data)
        calls.append(payload["model"])
        # Each arm gets a test failure, a malformed weak candidate, then a deep fix.
        if len(calls) % 3 == 2:
            return io.BytesIO(
                json.dumps(
                    {
                        "choices": [{"message": {"content": json.dumps(malformed)}}],
                        "usage": {"prompt_tokens": 123, "completion_tokens": 45},
                    }
                ).encode()
            )
        return reply(fixture.fix_candidate if payload["model"] == "deep" else fixture.candidates[0])

    with patch("urllib.request.urlopen", side_effect=http), patch("time.sleep"):
        report = run_live_evaluation(
            endpoint="https://mock/v1",
            api_key="mock",
            model="weak",
            deep_model="deep",
            fixtures=[fixture],
            arms=["baseline", "netron_plastic", "netron_race"],
            passes=1,
            k=3,
            lineage_path=tmp_path / "lineage.sqlite3",
        )
    # Baseline intentionally stays weak; both adaptive arms must escalate.
    assert calls == ["weak", "weak", "weak"] + ["weak", "weak", "deep"] * 2
    assert report["valid_comparison"] is True
    assert report["errors"] == []
    for name, arm in report["arms"].items():
        assert arm["provider_usage_complete"] is True
        assert arm["unknown_usage_token_upper_bound"] == 0
        assert arm["tokens"] == 568
        rejected = arm["tasks"][0]["attempts"][1]
        assert rejected["candidate"] == "candidate_schema_rejected"
        assert rejected["tokens"] == 168
        assert rejected["prompt_tokens"] == 123
        assert rejected["completion_tokens"] == 45
        assert not rejected["passed"] and not rejected["error"]
        if name != "baseline":
            assert arm["tasks"][0]["success"] is True
