"""Zero-provider-call tests for deep-only races and perturbed evaluation."""

import io
import json
from unittest.mock import patch

import pytest

from early_agi.bench.fixtures import perturb_fixture
from early_agi.bench.gates import apply_edits, evaluate_baseline_gates, write_workspace
from early_agi.bench.live_eval import evaluation_pack, run_live_evaluation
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
    assert "tests/test_p2_edges.py" in perturbed.file_map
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
    with ColdSink(path) as sink, MeraGraph(sink, str(path) + ".mera.sqlite3") as graph:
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
        task = json.loads(json.loads(req.data)["messages"][-1]["content"])["task"]
        return reply(perturbed.fix_candidate if "alpha-renamed" in task else fixture.fix_candidate)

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
    with ColdSink(path) as sink, MeraGraph(sink, str(path) + ".mera.sqlite3") as graph:
        assert all(lease["status"] == "PRUNED" for lease in sink.leases())
        assert len(graph.edges(relation="PRUNED")) == 2
        assert len(sink.records(kinds=("live_race_branch",))) == 2


def test_cli_rejects_live_only_perturbation_on_default_offline_path():
    from early_agi.bench.cli import main

    with pytest.raises(SystemExit):
        main(["--pass2-mode", "perturbed"])
