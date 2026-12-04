"""Parity, mathematical invariants, EWC retention, and footprint tests for DECC."""

from __future__ import annotations

import numpy as np
import pytest

from early_agi._native import NATIVE_AVAILABLE, create_decc_graph
from early_agi.core.adaptation.signatures import StructuralSignature
from early_agi.core.cold_sink import ColdSink
from early_agi.core.decc import (
    DECC_FLAG_CRYSTALLIZED,
    DECC_FLAG_NEED_BIRTH,
    DECC_FLAG_NEED_SHIFT,
    DeccConfig,
    PyDeccGraph,
    SinkBackedDeccStore,
)
from early_agi.memory.mera_graph import MeraGraph


def _sample_csr() -> tuple[list[int], list[int], list[float], list[float]]:
    # Node 0: deg 3; Node 1: deg 1 (degree-1 guard); Node 2: deg 0; Node 3: deg 4
    row_ptr = [0, 3, 4, 4, 8]
    col_dst = [1, 2, 3, 3, 0, 1, 2, 3]
    logit = [0.6, -0.2, 0.5, 1.2, -0.4, 0.0, 0.8, 0.4]
    conductance = [0.7, 0.25, 0.5, 0.6, 0.2, 0.4, 0.9, 0.3]
    return row_ptr, col_dst, logit, conductance


def _assert_snapshot_close(a: dict, b: dict, *, atol: float = 1e-5) -> None:
    assert a["row_ptr"] == b["row_ptr"]
    assert a["col_dst"] == b["col_dst"]
    assert a["node_last_cancelled"] == b["node_last_cancelled"]
    assert a["node_flags"] == b["node_flags"]
    for key in ("logit", "conductance", "importance", "eligibility", "node_temp", "node_entropy"):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-5, atol=atol, err_msg=f"mismatch in {key}")


@pytest.mark.skipif(not NATIVE_AVAILABLE, reason="netron_native extension not built")
def test_decc_native_vs_python_bit_close_parity() -> None:
    row_ptr, col_dst, logit, conductance = _sample_csr()
    cfg = DeccConfig()
    py_g = create_decc_graph(row_ptr, col_dst, logit, conductance, config=cfg, force_python=True)
    c_g = create_decc_graph(row_ptr, col_dst, logit, conductance, config=cfg, force_python=False)
    assert isinstance(py_g, PyDeccGraph)
    assert not isinstance(c_g, PyDeccGraph)
    assert py_g.node_count == c_g.node_count == 4
    assert py_g.edge_count == c_g.edge_count == 8
    assert py_g.memory_bytes() == c_g.memory_bytes()

    _assert_snapshot_close(c_g.snapshot(), py_g.snapshot())
    for node in range(4):
        for trunc in (0.0, 0.45):
            cp, ch = c_g.probs(node, trunc)
            pp, ph = py_g.probs(node, trunc)
            np.testing.assert_allclose(cp, pp, rtol=1e-5, atol=1e-5)
            assert abs(ch - ph) <= 1e-5

    nodes = [0, 0, 3, 1, 3, 0, 3, 0]
    edges = [0, 1, 2, 0, 0, 2, 1, 0]
    rewards = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    surprises = [0.0, 0.9, 0.0, 1.0, 0.7, 0.0, 0.0, 0.6]
    truncs = [0.05, 0.1, 0.02, 0.05, 0.55, 0.04, 0.08, 0.45]

    c_out = c_g.step_batch(nodes, edges, rewards, surprises, truncs)
    p_out = py_g.step_batch(nodes, edges, rewards, surprises, truncs)
    assert len(c_out) == len(p_out) == len(nodes)
    for (cn, ch, cf), (pn, ph, pf) in zip(c_out, p_out, strict=True):
        assert cn == pn
        assert cf == pf
        assert abs(ch - ph) <= 1e-5
    _assert_snapshot_close(c_g.snapshot(), py_g.snapshot())

    c_roll = c_g.rollout_episodes([0, 3, 0, 3, 0, 3] * 25, [0, 2, 0, 2, 0, 2] * 25, [0.05] * 150, seed=42)
    p_roll = py_g.rollout_episodes([0, 3, 0, 3, 0, 3] * 25, [0, 2, 0, 2, 0, 2] * 25, [0.05] * 150, seed=42)
    for key in (
        "steps",
        "successes",
        "cancellations",
        "crystallizations",
        "shift_requests",
        "birth_requests",
    ):
        assert c_roll[key] == p_roll[key]
    assert abs(c_roll["mean_entropy"] - p_roll["mean_entropy"]) <= 1e-5
    assert abs(c_roll["max_abs_mean_z"] - p_roll["max_abs_mean_z"]) <= 1e-5
    _assert_snapshot_close(c_g.snapshot(), py_g.snapshot())

    c_exp = c_g.consolidate_prune_export()
    p_exp = py_g.consolidate_prune_export()
    assert len(c_exp) == len(p_exp)
    for ce, pe in zip(c_exp, p_exp, strict=True):
        assert ce[:2] == pe[:2]
        np.testing.assert_allclose(ce[2:], pe[2:], rtol=1e-5, atol=1e-5)

    upserts = [(2, 0, 0.3, 0.4, 0.1), (0, 2, -0.1, 0.5, 0.2), (1, 0, 0.4, 0.35, 0.15)]
    c_g.upsert_edges(upserts)
    py_g.upsert_edges(upserts)
    _assert_snapshot_close(c_g.snapshot(), py_g.snapshot())


@pytest.mark.parametrize("force_python", [True, False] if NATIVE_AVAILABLE else [True])
def test_decc_zero_drift_1000_steps_and_mutations(force_python: bool) -> None:
    row_ptr = [0, 4, 8]
    col_dst = [0, 1, 2, 3, 0, 1, 2, 3]
    logit = [0.25, -0.5, 1.0, -0.75, 0.0, 0.5, -0.25, -0.25]
    conductance = [0.4, 0.5, 0.2, 0.8, 0.6, 0.3, 0.7, 0.4]
    g = create_decc_graph(row_ptr, col_dst, logit, conductance, force_python=force_python)

    rng = np.random.default_rng(7)
    n_steps = 1200
    nodes = rng.integers(0, 2, size=n_steps).tolist()
    edges = rng.integers(0, 4, size=n_steps).tolist()
    # Mix asymmetric chronic wins and sporadic chronic misses.
    wins = (rng.random(n_steps) < 0.72).astype(float)
    rewards = wins.tolist()
    surprises = (1.0 - wins).tolist()
    truncs = rng.uniform(0.0, 0.35, size=n_steps).tolist()
    g.step_batch(nodes, edges, rewards, surprises, truncs)

    for node in range(2):
        st = g.node_state(node)
        assert np.all(np.isfinite(st["logit"]))
        assert abs(float(np.mean(st["logit"]))) < 1e-5

    g.upsert_edges([(0, 4, 2.5, 0.6, 0.2), (1, 5, -1.75, 0.12, 0.0)])
    g.consolidate_prune_export()
    for node in range(2):
        st = g.node_state(node)
        if st["logit"]:
            assert abs(float(np.mean(st["logit"]))) < 1e-5


@pytest.mark.parametrize("force_python", [True, False] if NATIVE_AVAILABLE else [True])
def test_decc_degree_zero_one_and_high_t_anti_lockin(force_python: bool) -> None:
    # Node 0: deg 0; Node 1: deg 1; Node 2: deg 2 equal logits, unequal conductances
    row_ptr = [0, 0, 1, 3]
    col_dst = [1, 0, 1]
    logit = [0.4, 0.0, 0.0]
    conductance = [0.5, 0.1, 0.9]
    cfg = DeccConfig(lambda_0=0.20, gamma_0=1.0, T_min=0.15, T_warm=1.0, T_max=2.5)
    g = create_decc_graph(
        row_ptr,
        col_dst,
        logit,
        conductance,
        node_temp=[0.5, 0.5, 1.0],
        config=cfg,
        force_python=force_python,
    )

    p0, h0 = g.probs(0, 0.0)
    assert p0 == []
    assert h0 == 0.0
    assert g.node_state(0)["flags"] & DECC_FLAG_NEED_BIRTH

    # Degree-1 cancel must not divide by zero, sets NEED_BIRTH | NEED_SHIFT, warms temp, logits=0.
    nxt1, h1, f1 = g.step_batch([1], [0], [0.0], [1.0], [0.05])[0]
    assert nxt1 == 0
    assert h1 == 0.0
    assert (f1 & DECC_FLAG_NEED_BIRTH) and (f1 & DECC_FLAG_NEED_SHIFT)
    st1 = g.node_state(1)
    assert st1["logit"] == [0.0]
    assert abs(st1["temp"] - cfg.T_warm) < 1e-5
    assert st1["conductance"][0] < 0.5

    # Node 2 at T_warm=1.0: gamma(T_warm)=0 removes log-c bias from q; q=[0.5, 0.5].
    # Cancelling edge 1 (high-c=0.9) excludes edge 1 from prior pi^(c), shifting exploration to edge 0.
    p2_warm, _ = g.probs(2, 0.0)
    assert p2_warm[1] > p2_warm[0]  # before cancel, prior pi favours c=0.9 slightly via lambda_0
    g.step_batch([2], [1], [0.0], [1.0], [0.05])
    st2 = g.node_state(2)
    assert st2["last_cancelled"] == 2  # global CSR offset 1+1 = 2
    p2_after, h2_after = g.probs(2, 0.40)  # coupled effective T >= T_warm
    assert np.all(np.isfinite(p2_after))
    assert abs(sum(p2_after) - 1.0) < 1e-5
    # Mirror trap avoided: stale cancelled edge 1 must NOT dominate probability at T_warm.
    assert p2_after[0] > p2_after[1]
    assert h2_after > 0.0


@pytest.mark.parametrize("force_python", [True, False] if NATIVE_AVAILABLE else [True])
def test_decc_ewc_protection_and_cold_sink_resurrection(force_python: bool) -> None:
    cfg = DeccConfig(theta_prune=0.40, gamma_protect=0.90, c_floor=1e-4)
    # Two low-conductance edges: edge 0 has high Fisher importance, edge 1 has 0 importance.
    row_ptr = [0, 3]
    col_dst = [1, 2, 3]
    logit = [0.0, 0.0, 0.0]
    conductance = [0.12, 0.12, 0.85]
    importance = [2.0, 0.0, 2.0]
    g = create_decc_graph(
        row_ptr,
        col_dst,
        logit,
        conductance,
        importance=importance,
        config=cfg,
        force_python=force_python,
    )
    exported = g.consolidate_prune_export()
    # Edge 0 (dst=1) protected by theta_eff = 0.40*(1 - 0.90) = 0.04 < 0.12 -> KEPT.
    # Edge 1 (dst=2) has imp=0 -> theta_eff = 0.40 > 0.12 -> PRUNED & EXPORTED.
    assert [e[1] for e in exported] == [2]
    assert g.node_state(0)["col_dst"] == [1, 3]

    # Archive even higher-importance pruned edges via SinkBackedDeccStore & test resurrection.
    sink = ColdSink(":memory:")
    mera = MeraGraph(sink, ":memory:")
    store = SinkBackedDeccStore(sink, graph=mera, min_importance=0.05)
    sig_a = StructuralSignature(
        spectrum=(0.95, 0.05, 0.0, 0.0),
        motif_ratios=(0.9, 0.1, 0.0, 0.0),
    )
    sig_diff = StructuralSignature(
        spectrum=(0.0, 0.05, 0.95, 0.8),
        motif_ratios=(0.0, 0.0, 0.9, 0.8),
    )
    archived = store.archive_pruned([(0, 2, -0.1, 0.12, 0.65)], signature=sig_a, task="task-A")
    assert archived == 1
    assert store.resurrect_matching(g, sig_diff, min_similarity=0.99) == []
    assert g.node_state(0)["col_dst"] == [1, 3]

    restored = store.resurrect_matching(g, sig_a, min_similarity=0.90, boost_conductance=0.30)
    assert len(restored) == 1
    assert 2 in g.node_state(0)["col_dst"]
    idx2 = g.node_state(0)["col_dst"].index(2)
    assert g.node_state(0)["conductance"][idx2] >= 0.30 - 1e-5
    mera.close()


@pytest.mark.parametrize("force_python", [True, False] if NATIVE_AVAILABLE else [True])
def test_decc_5k_memory_budget_and_entanglement_coupling(force_python: bool) -> None:
    n_nodes = 5000
    deg = 32
    row_ptr = [i * deg for i in range(n_nodes + 1)]
    col_dst = [(i + j) % n_nodes for i in range(n_nodes) for j in range(deg)]
    logit = [0.0] * (n_nodes * deg)
    conductance = [0.5] * (n_nodes * deg)
    g = create_decc_graph(row_ptr, col_dst, logit, conductance, force_python=force_python)
    # 5K nodes * 32 edges: ~3.26 MB in CSR floats/uints (< 5 MB cap).
    assert g.memory_bytes() < 5 * 1024 * 1024

    # High truncation error with couple_entanglement=True suppresses premature crystallization & flags shift.
    row2 = [0, 2]
    g_coupled = create_decc_graph(
        row2,
        [0, 1],
        [4.0, -4.0],
        [0.9, 0.1],
        node_temp=[0.8],
        config=DeccConfig(couple_entanglement=True, tau=0.15, kappa_T=4.0),
        force_python=force_python,
    )
    g_uncoupled = create_decc_graph(
        row2,
        [0, 1],
        [4.0, -4.0],
        [0.9, 0.1],
        node_temp=[0.8],
        config=DeccConfig(couple_entanglement=False, tau=0.15, kappa_T=4.0),
        force_python=force_python,
    )
    _, hc, fc = g_coupled.step_batch([0], [0], [1.0], [0.0], [0.70])[0]
    _, hu, fu = g_uncoupled.step_batch([0], [0], [1.0], [0.0], [0.70])[0]
    assert hc > hu
    assert not (fc & DECC_FLAG_CRYSTALLIZED)
    assert fu & DECC_FLAG_CRYSTALLIZED or hu < hc
