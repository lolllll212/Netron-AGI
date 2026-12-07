"""Deterministic Dhillon bipartite spectral partition tests."""

# ruff: noqa: E402

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from early_agi.backends.bounded_chi import spectral_split


def test_block_diagonal_matrix_recovers_noiseless_coclusters() -> None:
    matrix = np.asarray(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    result = spectral_split(matrix, chi_max=2)
    assert result.entities == ((0, 1), (2, 3))
    assert result.constraints == ((0, 1), (2, 3))
    assert result.chi == 2
    assert result.normalized_cut == pytest.approx(0.0, abs=1e-8)
    assert result.cut_edges == ()
    assert not result.boundary_entities
    assert not result.boundary_constraints
    assert result.as_dict() == spectral_split(matrix, chi_max=2).as_dict()


def test_cross_partition_entity_is_marked_as_cut_edge_boundary() -> None:
    matrix = np.asarray([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    result = spectral_split(matrix, chi_max=2)
    assert result.chi <= 2
    assert result.cut_edges
    assert result.boundary_entities
    assert result.boundary_constraints
    assert 1 in result.boundary_entities


def test_chi_one_forces_one_active_partition_and_isolates_zero_degree_nodes() -> None:
    matrix = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    result = spectral_split(matrix, chi_max=1)
    assert result.entities == ((0,), (1,))
    assert result.constraints == ((0,), (1,), (2,))
    assert result.chi == 4


def test_invalid_weights_and_cap_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        spectral_split([[1.0, -1.0]], 2)
    with pytest.raises(ValueError, match="chi_max"):
        spectral_split([[1.0]], 0)
    with pytest.raises(ValueError, match="non-finite"):
        spectral_split([[float("nan")]], 1)
