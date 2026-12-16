"""Adversarial numerical and structural invariants for the DECC CSR kernel."""

# ruff: noqa: E402

from __future__ import annotations

import math
import random

import pytest

np = pytest.importorskip("numpy")

from early_agi.core.decc import (
    DECC_FLAG_CRYSTALLIZED,
    DECC_FLAG_NEED_BIRTH,
    DECC_FLAG_NEED_SHIFT,
    DeccConfig,
    PyDeccGraph,
)

_ALL_FLAGS = DECC_FLAG_NEED_BIRTH | DECC_FLAG_NEED_SHIFT | DECC_FLAG_CRYSTALLIZED


def _graph(**overrides) -> PyDeccGraph:
    kwargs = {
        "row_ptr": [0, 2],
        "col_dst": [0, 1],
        "logit": [0.25, -0.25],
        "conductance": [0.5, 0.5],
    }
    kwargs.update(overrides)
    return PyDeccGraph(**kwargs)


def _adversarial_graph() -> PyDeccGraph:
    # Degrees 0, 1, 3, and 2 exercise every CSR boundary in one graph.
    return PyDeccGraph(
        row_ptr=[0, 0, 1, 4, 6],
        col_dst=[1, 0, 2, 3, 0, 1],
        logit=[0.4, 0.8, -0.3, 0.1, 0.5, -0.5],
        conductance=[0.5, 0.7, 0.2, 0.9, 0.4, 0.6],
    )


def _assert_invariants(graph: PyDeccGraph, trunc_err: float = 0.0) -> None:
    assert graph.row_ptr[0] == 0
    assert graph.row_ptr[-1] == graph.n_edges
    assert np.all(graph.row_ptr[1:] >= graph.row_ptr[:-1])
    for node in range(graph.n_nodes):
        start = int(graph.row_ptr[node])
        end = int(graph.row_ptr[node + 1])
        degree = end - start
        probabilities, entropy = graph.probs(node, trunc_err)
        state = graph.node_state(node)
        assert math.isfinite(state["temp"])
        # State is float32 while the normalized config bounds are Python floats.
        assert graph.cfg.T_min - 1e-6 <= state["temp"] <= graph.cfg.T_max + 1e-6
        assert 0.0 <= entropy <= 1.0
        assert abs(entropy - state["entropy"]) <= 1e-6
        assert state["flags"] & ~_ALL_FLAGS == 0
        assert -1 <= state["last_cancelled"] < graph.n_edges
        assert all(math.isfinite(value) for value in state["logit"])
        assert all(math.isfinite(value) and value >= 0.0 for value in state["importance"])
        assert all(math.isfinite(value) and 0.0 <= value <= 10.0 for value in state["eligibility"])
        assert all(
            math.isfinite(value) and graph.cfg.c_floor - 1e-6 <= value <= graph.cfg.c_max + 1e-6
            for value in state["conductance"]
        )
        if degree == 0:
            assert probabilities == []
            assert entropy == 0.0
            assert state["flags"] & DECC_FLAG_NEED_BIRTH
            continue
        assert len(probabilities) == degree
        assert all(math.isfinite(value) and value >= 0.0 for value in probabilities)
        assert abs(sum(probabilities) - 1.0) <= 2e-6
        assert abs(math.fsum(state["logit"]) / degree) <= 1e-4
        if degree == 1:
            assert probabilities == [1.0]
            assert entropy == 0.0
            assert state["logit"] == [0.0]


def test_simplex_entropy_temperature_conductance_and_flag_invariants() -> None:
    graph = _adversarial_graph()
    for trunc_err in (-1.0, 0.0, 0.05, 0.5, 10.0, float("nan"), float("inf")):
        _assert_invariants(graph, trunc_err)


def test_degree_zero_and_degree_one_guards() -> None:
    graph = _adversarial_graph()
    probabilities, entropy = graph.probs(0, 0.0)
    assert probabilities == []
    assert entropy == 0.0
    next_edge, entropy, flags = graph.step_batch([0], [0], [1.0], [0.0], [0.0])[0]
    assert (next_edge, entropy, flags) == (0, 0.0, DECC_FLAG_NEED_BIRTH)

    assert graph.probs(1, 0.0) == ([1.0], 0.0)
    next_edge, entropy, flags = graph.step_batch([1], [0], [0.0], [1.0], [0.5])[0]
    assert next_edge == 0
    assert entropy == 0.0
    assert flags & DECC_FLAG_NEED_BIRTH
    assert flags & DECC_FLAG_NEED_SHIFT
    state = graph.node_state(1)
    assert state["logit"] == [0.0]
    assert abs(state["temp"] - graph.cfg.T_warm) <= 1e-6
    assert state["conductance"][0] < 0.5


def test_invalid_csr_shapes_and_nonfinite_inputs_are_rejected() -> None:
    bad_inputs = [
        {"row_ptr": []},
        {"row_ptr": [1, 2]},
        {"row_ptr": [0, 1]},
        {"row_ptr": [0, 2, 1, 2]},
        {"logit": [0.0]},
        {"conductance": [0.5]},
        {"importance": [0.0]},
        {"eligibility": [0.0]},
        {"node_temp": [0.5, 0.5]},
        {"logit": [float("nan"), 0.0]},
        {"conductance": [float("inf"), 0.5]},
        {"importance": [float("nan"), 0.0]},
        {"eligibility": [float("inf"), 0.0]},
        {"node_temp": [float("nan")]},
    ]
    for overrides in bad_inputs:
        with pytest.raises(ValueError):
            _graph(**overrides)

    graph = _graph()
    with pytest.raises(ValueError):
        graph.probs(2, 0.0)
    with pytest.raises(ValueError):
        graph.step_batch([0], [2], [1.0], [0.0], [0.0])
    with pytest.raises(ValueError):
        graph.step_batch([0], [0, 1], [1.0], [0.0], [0.0])


def test_adversarial_config_and_edge_values_are_normalized() -> None:
    graph = PyDeccGraph(
        row_ptr=[0, 2, 3],
        col_dst=[1, 0, 0],
        logit=[4.0, -4.0, 8.0],
        conductance=[-5.0, 0.0, 9.0],
        importance=[-1.0, 2.0, 0.0],
        node_temp=[-100.0, 100.0],
        config={"T_min": -5.0, "T_warm": -10.0, "T_max": -20.0, "c_floor": -1.0, "c_max": -2.0},
    )
    assert graph.cfg.T_min == pytest.approx(0.01)
    assert graph.cfg.T_warm == pytest.approx(0.11)
    assert graph.cfg.T_max == pytest.approx(0.11)
    assert graph.cfg.c_floor == pytest.approx(1e-4)
    assert graph.cfg.c_max == pytest.approx(1.0)
    np.testing.assert_allclose(graph.conductance, [1e-4, 1e-4, 1.0], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(graph.importance, [0.0, 2.0, 0.0])
    np.testing.assert_allclose(graph.node_temp, [0.01, 0.11], rtol=1e-6)
    assert graph.node_state(1)["logit"] == [0.0]
    _assert_invariants(graph)


def test_adversarial_steps_are_deterministic_and_preserve_invariants() -> None:
    first = _adversarial_graph()
    second = _adversarial_graph()
    rng = random.Random(19)
    special = [0.0, 1.0, -1.0, float("nan"), float("inf"), float("-inf")]
    degrees = [0, 1, 3, 2]
    for index in range(96):
        node = rng.randrange(4)
        edge = rng.randrange(degrees[node]) if degrees[node] else 0
        reward = special[(index + node) % len(special)]
        surprise = special[(2 * index + edge) % len(special)]
        trunc_err = special[(3 * index + node) % len(special)]
        args = ([node], [edge], [reward], [surprise], [trunc_err])
        out_first = first.step_batch(*args)
        out_second = second.step_batch(*args)
        assert out_first == out_second
        next_edge, entropy, flags = out_first[0]
        assert math.isfinite(entropy)
        assert 0 <= next_edge < max(1, degrees[node])
        assert flags & ~_ALL_FLAGS == 0
        if index % 24 == 23:
            assert first.snapshot() == second.snapshot()
            _assert_invariants(first)
            _assert_invariants(second)
    assert first.snapshot() == second.snapshot()


def test_entropy_flags_track_crystallization_and_shift_requests() -> None:
    config = DeccConfig(theta_cryst=0.9, theta_shift=0.1, tau=0.05, kappa_T=3.0)
    graph = PyDeccGraph(
        row_ptr=[0, 2],
        col_dst=[0, 1],
        logit=[0.0, 0.0],
        conductance=[0.5, 0.5],
        config=config,
    )
    _, entropy, flags = graph.step_batch([0], [0], [0.0], [1.0], [1.0])[0]
    assert entropy > config.theta_shift
    assert flags & DECC_FLAG_NEED_SHIFT
    assert not flags & DECC_FLAG_CRYSTALLIZED
    _assert_invariants(graph)
