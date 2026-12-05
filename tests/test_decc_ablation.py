"""Integration tests for Phase 3 DECC wiring across Netron-AGI components and 4-way ablation."""

from __future__ import annotations

import hashlib
from pathlib import Path

from early_agi.bench.decc_ablation import run_decc_ablation
from early_agi.config import Settings
from early_agi.core.adaptation.directives import DirectivePool
from early_agi.core.adaptation.signatures import StructuralSignature
from early_agi.core.cold_sink import ColdSink
from early_agi.memory.mera_graph import MeraGraph
from early_agi.memory.reflex import CompiledReflex, ReflexEdit, ReflexLibrary, task_signature


class _StubAdapter:
    def __init__(self) -> None:
        self.tier = "fast"

    def shift(self) -> None:
        self.tier = "deep"


class _StubMemory:
    def __init__(self, sink: ColdSink) -> None:
        self.sink = sink
        self.events: list[tuple[str, dict]] = []

    def event(self, directive: str, **details) -> None:
        self.events.append((directive, details))


def test_settings_learning_mode_validation() -> None:
    s_default = Settings.from_env({}, load_dotenv=False)
    assert s_default.learning_mode == "legacy"

    s_decc = Settings.from_env({"EARLY_AGI_MODE": "decc"}, load_dotenv=False)
    assert s_decc.learning_mode == "decc"

    s_alias = Settings.from_env({"EARLY_AGI_LEARNING_MODE": "decc"}, load_dotenv=False)
    assert s_alias.learning_mode == "decc"


def test_directive_pool_decc_cancels_failing_winner() -> None:
    legacy = DirectivePool(":memory:", use_decc=False)
    legacy.record("balanced", 1.2, held_out=True)
    assert legacy.active().directive_id == "balanced"
    legacy.record("balanced", 0.0)
    # Legacy SQL pool remains stuck on higher average score even after failure.
    assert legacy.active().directive_id == "balanced"
    legacy.close()

    decc = DirectivePool(":memory:", use_decc=True)
    decc.record("balanced", 1.2, held_out=True)
    assert decc.active().directive_id == "balanced"
    decc.record("balanced", 0.0, surprise=1.0)
    assert decc.active().directive_id != "balanced"
    decc.close()


def test_reflex_library_and_mera_decc_routing_and_resurrection(tmp_path: Path) -> None:
    before = "X = 1\n"
    (tmp_path / "m.py").write_bytes(before.encode("utf-8"))
    pre_sha = hashlib.sha256(before.encode("utf-8")).hexdigest()
    edit = ReflexEdit("m.py", "X = 2\n", (pre_sha,))

    sink = ColdSink(":memory:")
    graph = MeraGraph(sink, ":memory:", use_decc=True)
    lib = ReflexLibrary(graph, confidence_threshold=0.25, use_decc=True)

    sig = task_signature("fix_m")
    h1 = graph.put_node(
        "reflex",
        {"name": "rx_one", "edits": [edit.as_dict()], "expected_gates": ["g"], "task_signatures": [sig]},
        scale=1,
    )
    h2 = graph.put_node(
        "reflex",
        {"name": "rx_two", "edits": [edit.as_dict()], "expected_gates": ["g"], "task_signatures": [sig]},
        scale=1,
    )
    for idx in range(3):
        ep1 = graph.put_node("episode", {"k": f"a_{idx}"}, scale=0, eta_cog=1.0)
        ep2 = graph.put_node("episode", {"k": f"b_{idx}"}, scale=0, eta_cog=1.0)
        graph.link(ep1, h1, "compiled_from")
        graph.link(ep2, h2, "compiled_from")
    rx1 = CompiledReflex(h1, "rx_one", (edit,), ("g",), (), 3, "", 0, 0, (sig,), 0.8)
    rx2 = CompiledReflex(h2, "rx_two", (edit,), ("g",), (), 3, "", 0, 0, (sig,), 0.7)
    lib.record(rx1, ok=True, eta_cog=1.0, predicted_eta=1.0)
    lib.record(rx2, ok=True, eta_cog=1.0, predicted_eta=1.0)
    assert lib.match(tmp_path, task="fix_m") is not None

    # Repeated failures on rx1 cancel rx1 in DECC and pivot selection to rx2 immediately.
    lib.record(rx1, ok=False, eta_cog=0.0, predicted_eta=1.0)
    lib.record(rx1, ok=False, eta_cog=0.0, predicted_eta=1.0)
    chosen = lib.match(tmp_path, task="fix_m")
    assert chosen is not None
    assert chosen.hash == h2

    # Strategy recall via MERA + DECC cancels failing rule on failure and preserves structural recall.
    topo = StructuralSignature((0.9, 0.1, 0.0), (0.9, 0.1, 0.0))
    graph.put_node(
        "strategy_pattern", {"pattern_id": "cut_a", "module_cut": "cut_a"}, scale=1, signature=topo
    )
    graph.put_node(
        "strategy_pattern", {"pattern_id": "cut_b", "module_cut": "cut_b"}, scale=1, signature=topo
    )
    first = graph.recall_decomposition_strategy(topo, min_similarity=0.75)
    assert first is not None
    graph.record_decc_outcome(first["pattern_id"], ok=False, surprise=1.0)
    second = graph.recall_decomposition_strategy(topo, min_similarity=0.75)
    assert second is not None
    assert second["pattern_id"] != first["pattern_id"]
    graph.close()


def test_solve_governance_separates_area_vs_volume_law(tmp_path: Path) -> None:
    from early_agi.solve.governance import SolveGovernance

    sink = ColdSink(":memory:")
    mem = _StubMemory(sink)
    gov_decc = SolveGovernance(tmp_path, mem, learning_mode="decc")
    area_adapter = _StubAdapter()
    gov_decc.failed(area_adapter, 160, truncation_error=0.04)
    assert area_adapter.tier == "fast"  # Stays on fast tier for area-law patch/verify failure!
    assert all(
        not details.get("rollback", False) for directive, details in mem.events if directive == "RECALL_SINK"
    )

    stall_adapter = _StubAdapter()
    gov_decc.failed(stall_adapter, 160, truncation_error=0.04, capability_failure=True)
    assert stall_adapter.tier == "deep"  # Escalates immediately on fast-tier capability stall!
    assert any(
        directive == "SHIFT_COORDINATE" and details.get("reason") == "fast_capability_stall"
        for directive, details in mem.events
    )

    vol_adapter = _StubAdapter()
    gov_decc.failed(vol_adapter, 160, truncation_error=0.72)
    assert vol_adapter.tier == "deep"  # Immediately shifts on high SVD entanglement!
    gov_decc.close()


def test_four_way_decc_ablation_metrics() -> None:
    report = run_decc_ablation(rollout_episodes=2000)
    summary = report["summary"]
    conds = report["conditions"]

    assert summary["within_5min_budget"] is True
    assert summary["full_decc_max_abs_mean_z"] < 1e-5
    assert conds["decc_full"]["rollout"]["crystallizations"] > 0
    assert conds["decc_full"]["rollout"]["pytest_passed"] is True
    assert conds["legacy_v060"]["rollout"]["pytest_passed"] is True

    # Full DECC reduces tokens vs legacy (stays fast on area-law bugs, shifts on volume-law refactors).
    assert conds["decc_full"]["routing"]["total_tokens"] < conds["legacy_v060"]["routing"]["total_tokens"]
    assert conds["decc_full"]["routing"]["area_fast_resolutions"] > 0

    # Full DECC eliminates volume-law wasted local cancels compared to uncoupled DECC.
    assert (
        conds["decc_full"]["routing"]["volume_wasted_local_cancels"]
        < conds["decc_uncoupled"]["routing"]["volume_wasted_local_cancels"]
    )
    # Full DECC cuts continual Task A -> Task B forgetting rate relative to legacy.
    assert (
        conds["decc_full"]["retention"]["forgetting_rate"]
        < conds["legacy_v060"]["retention"]["forgetting_rate"]
    )
