"""Real THRML integration tests, skipped without the optional extra."""

import itertools

import numpy as np
import pytest

from early_agi.backends.thrml_backend import BlockGibbsSchedule, ThrmlBackend


def test_validation_before_optional_import():
    backend = ThrmlBackend()
    for kwargs in (
        {"beta": float("nan")},
        {"biases": [float("inf")]},
        {"initial_state": [0]},
        {"schedule": {"n_samples": 1.5}},
    ):
        with pytest.raises(ValueError):
            backend.block_gibbs([[0]], **kwargs)


def test_real_thrml_reproducible_dense_ising_and_exact_moments():
    pytest.importorskip("thrml")
    backend = ThrmlBackend()
    matrix = np.array([[0, 0.4, -0.2], [0.4, 0, 0.3], [-0.2, 0.3, 0]])
    field = np.array([0.2, -0.15, 0.1])
    schedule = BlockGibbsSchedule(n_warmup=200, n_samples=5000, thinning=2, seed=23)
    first = backend.block_gibbs(matrix, field, schedule=schedule)
    second = backend.block_gibbs(matrix, field, schedule=schedule)
    assert first.adapter == "thrml" and first.backend == "thrml.ising_ebm"
    np.testing.assert_array_equal(first.states, second.states)
    assert first.states.shape == (5000, 3)
    assert set(np.unique(first.states)) <= {-1, 1}
    expected_energy = np.array([backend.energy(s, matrix, field) for s in first.states])
    np.testing.assert_allclose(first.energies, expected_energy)
    states = np.array(list(itertools.product([-1, 1], repeat=3)))
    energies = np.array([backend.energy(s, matrix, field) for s in states])
    weights = np.exp(-energies)
    exact_mean = weights @ states / weights.sum()
    np.testing.assert_allclose(first.states.mean(axis=0), exact_mean, atol=0.09)


def test_real_empty_zero_samples_and_bias_sign():
    pytest.importorskip("thrml")
    backend = ThrmlBackend()
    assert backend.block_gibbs(np.zeros((0, 0)), schedule={"n_samples": 3}).states.shape == (3, 0)
    assert backend.block_gibbs([[0]], schedule={"n_samples": 0}).states.shape == (0, 1)
    sample = backend.block_gibbs([[0]], [3], initial_state=[-1], schedule={"n_samples": 200, "n_warmup": 20})
    assert sample.states.mean() > 0.9


def test_missing_optional_dependency_is_actionable(monkeypatch):
    import builtins

    from early_agi.backends.thrml_backend import ThrmlUnavailableError

    original = builtins.__import__

    def absent(name, *args, **kwargs):
        if name in {"jax", "thrml"}:
            raise ImportError("deliberately absent")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", absent)
    with pytest.raises(ThrmlUnavailableError, match=r"early-agi\[thrml\]"):
        ThrmlBackend().block_gibbs([[0]])


@pytest.mark.parametrize("value", [1.0, "2", True, float("inf"), float("nan"), -1])
@pytest.mark.parametrize("key", ["n_warmup", "n_samples", "thinning", "seed"])
def test_invalid_counts_and_seeds_fail_before_optional_import(key, value):
    with pytest.raises(ValueError):
        ThrmlBackend().block_gibbs([[0]], schedule={key: value})


def test_seed_width_is_not_silently_truncated():
    with pytest.raises(ValueError, match="32-bit"):
        ThrmlBackend().block_gibbs([[0]], schedule={"seed": 2**32})


def test_real_float32_overflow_is_rejected():
    pytest.importorskip("thrml")
    import jax

    if jax.config.x64_enabled:
        pytest.skip("overflow regression targets default JAX float32")
    with pytest.raises(ValueError, match="precision"):
        ThrmlBackend().block_gibbs([[0]], biases=[1e100])
    with pytest.raises(ValueError, match="precision"):
        ThrmlBackend().block_gibbs([[0]], biases=[1e30], beta=1e30)


def test_integer_numpy_schedule_and_resolved_seed_metadata():
    pytest.importorskip("thrml")
    result = ThrmlBackend().block_gibbs([[0]], schedule={"seed": None, "n_samples": np.int64(0)})
    assert result.states.shape == (0, 1)
    assert result.metadata["seed"] == 17
