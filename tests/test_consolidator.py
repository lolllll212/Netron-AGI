"""Offline maintenance is scoped, append-only and repeatable."""

import json
from concurrent.futures import ThreadPoolExecutor

from early_agi.core.cold_sink import ColdSink, SinkScope
from early_agi.core.consolidator import consolidate, graph_path, main
from early_agi.memory.mera_graph import MeraGraph

SIGNATURE = {"spectrum": [1.0, 0.0], "motif_ratios": [0.5, 0.5]}


def episode(sink, index, *, user="alice", eta=1.0, verified=True, guidance="lock tests"):
    return sink.put(
        "trajectory",
        {
            "id": index,
            "completed": True,
            "gates": {"tests_passing": verified},
            "structural_signature": SIGNATURE,
            "guidance": guidance,
        },
        eta_cog=eta,
        scope=SinkScope(user_id=user),
    )


def test_promotes_scoped_recurring_rules_idempotently_and_checkpoints(tmp_path):
    path = tmp_path / "sink.db"
    with ColdSink(path) as sink:
        for i in range(4):
            episode(sink, i)
        episode(sink, 8, user="bob", guidance="bob secret")
        episode(sink, 9, verified=False)
        episode(sink, 10, eta=-1)
    first = consolidate(path, user_id="alice")
    assert first["scanned_records"] == 4
    assert first["promoted_rules"] == 2
    assert first["wal_checkpointed"]
    assert first["llm_tokens"] == 0
    with ColdSink(path) as sink:
        commits_before = sink._conn.execute("SELECT COUNT(*) FROM state_commits").fetchone()[0]
    second = consolidate(path, user_id="alice")
    with ColdSink(path) as sink:
        assert sink._conn.execute("SELECT COUNT(*) FROM state_commits").fetchone()[0] == commits_before
    assert second["promoted_rules"] == second["superseded_rules"] == second["scanned_records"] == 0
    with ColdSink(path) as sink, MeraGraph(sink, graph_path(path, "alice")) as graph:
        assert [r["scale"] for r in graph.rules()] == [1, 2]
        assert "bob secret" not in json.dumps(graph.rules())
    assert consolidate(path, user_id="bob")["promoted_rules"] == 0


def test_better_rule_supersedes_without_deletion(tmp_path):
    path = tmp_path / "sink.db"
    with ColdSink(path) as sink:
        episode(sink, 1)
        episode(sink, 2)
    consolidate(path, user_id="alice")
    with ColdSink(path) as sink:
        episode(sink, 3, eta=2, guidance="new superior rule")
    report = consolidate(path, user_id="alice")
    assert report["superseded_rules"] == 1
    with ColdSink(path) as sink, MeraGraph(sink, graph_path(path, "alice")) as graph:
        assert len(graph.rules()) == 1
        assert len(graph.rules(latest_only=False)) == 2
        assert graph.rules()[0]["payload"]["guidance"] == "new superior rule"
        assert len(graph.edges(relation="SUPERSEDED")) == 1


def test_parallel_passes_serialize_and_cli_is_json(tmp_path, capsys):
    path = tmp_path / "sink.db"
    with ColdSink(path) as sink:
        episode(sink, 1)
        episode(sink, 2)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: consolidate(path, user_id="alice"), range(2)))
    assert sum(r["promoted_rules"] for r in results) == 1
    assert main(["--sink", str(path), "--user-id", "alice"]) == 0
    assert json.loads(capsys.readouterr().out)["promoted_rules"] == 0


def test_native_green_episodes_and_replay_failure_are_conservative(tmp_path, monkeypatch):
    from early_agi.gauge.synthesizer import Synthesizer

    path = tmp_path / "sink.db"
    with ColdSink(path) as sink:
        for index in range(2):
            sink.put(
                "uv_state",
                {
                    "label": str(index),
                    "directive": "CRYSTALLIZE",
                    "coupling_shape": [2, 2],
                    "gates": {"syntax_valid": "pass", "tests_passing": "pass"},
                },
                eta_cog=1,
            )
    monkeypatch.setattr(Synthesizer, "_benchmark", lambda *a, **kw: {"ok": False, "detail": "regression"})
    result = consolidate(path)
    assert result["scanned_records"] == 2
    assert result["promoted_operators"] == 0
    assert result["pruned_operators"] == 1
    assert result["promoted_rules"] == 1


def test_decay_uses_historical_age_and_does_not_delete_reflex(tmp_path):
    import time
    from unittest.mock import patch

    from early_agi.memory.reflex import ReflexLibrary

    path = tmp_path / "sink.db"
    with (
        ColdSink(path) as sink,
        MeraGraph(sink, graph_path(path)) as graph,
        patch("time.time", return_value=time.time() - 100 * 3600),
    ):
        digest = graph.put_node("reflex", {"edits": [{"path": "a.py", "content": "x=1"}]}, scale=1)
    result = consolidate(path)
    assert result["decayed_reflexes"] == result["retired_reflexes"] == 1
    with ColdSink(path) as sink, MeraGraph(sink, graph_path(path)) as graph:
        assert sink.get(digest)
        assert ReflexLibrary(graph).match(tmp_path) is None
    assert consolidate(path)["decayed_reflexes"] == 0


def _spawn_consolidate(path):
    return consolidate(path, user_id="alice")


def test_spawned_process_passes_are_idempotent(tmp_path):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    path = tmp_path / "sink.db"
    with ColdSink(path) as sink:
        episode(sink, 1)
        episode(sink, 2)
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(_spawn_consolidate, [str(path)] * 2))
    assert sum(r["promoted_rules"] for r in results) == 1


def test_chain_only_observations_are_replay_gated(tmp_path):
    from early_agi.gauge.synthesizer import Synthesizer

    path = tmp_path / "sink.db"
    with ColdSink(path) as sink:
        for i in range(2):
            sink.put(
                "uv_state",
                {"state": {"task": f"history-{i}", "eta": 0}, "gates": {"safe": "pass"}},
                eta_cog=0,
            )
        synth = Synthesizer(sink=sink)
        for i in range(2):
            synth.observe_operator_chain(
                ["capture_baseline", "apply_candidate"],
                ok=True,
                eta=1,
                tick_hash=f"tick-{i}",
                gates={"syntax_valid": "pass", "tests_passing": "pass"},
            )
    report = consolidate(path)
    assert report["promoted_operators"] == 1
    assert consolidate(path)["promoted_operators"] == 0


def test_cursor_connection_is_closed_after_pass(tmp_path, monkeypatch):
    import sqlite3

    import pytest

    import early_agi.core.consolidator as module

    real_connect = sqlite3.connect
    cursors = []

    def connect(database, *args, **kwargs):
        connection = real_connect(database, *args, **kwargs)
        if str(database).endswith(".cursor"):
            cursors.append(connection)
        return connection

    monkeypatch.setattr(module.sqlite3, "connect", connect)
    consolidate(tmp_path / "sink.db")
    assert len(cursors) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        cursors[0].execute("SELECT 1")
