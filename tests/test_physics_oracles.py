"""Exact finite-protocol oracles for the thermodynamic verification tests.

The two-state driven system is small enough to enumerate its full joint
state/work distribution.  No Monte Carlo estimate is used: Jarzynski's
identity, excess work, and entropy production are checked against exact sums.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

import pytest


@dataclass(frozen=True)
class ProtocolResult:
    mean_work: float
    free_energy_change: float
    jarzynski_average: float
    jarzynski_rhs: float
    excess_work: float
    entropy_production: float
    normalization: float
    final_state: tuple[float, float]


def _equilibrium(delta: float, beta: float) -> tuple[float, float]:
    excited = math.exp(-beta * delta)
    partition = 1.0 + excited
    return 1.0 / partition, excited / partition


def _free_energy(delta: float, beta: float) -> float:
    return -math.log1p(math.exp(-beta * delta)) / beta


def _run_protocol(deltas: list[float], *, beta: float, mixing: float) -> ProtocolResult:
    """Raise the excited level through ``deltas`` with a detailed-balance bath.

    At each step the control parameter changes instantaneously, so state 1 does
    work ``delta_next - delta_now``.  The subsequent thermal kernel stays in
    the current state with probability ``1-mixing`` or samples the new Gibbs
    distribution with probability ``mixing``.
    """

    if len(deltas) < 2:
        raise ValueError("a protocol needs at least two control values")
    if beta <= 0.0 or not 0.0 <= mixing <= 1.0:
        raise ValueError("invalid inverse temperature or mixing probability")
    initial = _equilibrium(deltas[0], beta)
    joint: dict[tuple[int, float], float] = {(state, 0.0): initial[state] for state in (0, 1)}
    for delta_now, delta_next in pairwise(deltas):
        lifted: dict[tuple[int, float], float] = defaultdict(float)
        change = delta_next - delta_now
        for (state, work), probability in joint.items():
            lifted[(state, work + (change if state else 0.0))] += probability
        equilibrium = _equilibrium(delta_next, beta)
        relaxed: dict[tuple[int, float], float] = defaultdict(float)
        for (state, work), probability in lifted.items():
            relaxed[(state, work)] += probability * (1.0 - mixing)
            for destination in (0, 1):
                relaxed[(destination, work)] += probability * mixing * equilibrium[destination]
        joint = relaxed

    normalization = math.fsum(joint.values())
    mean_work = math.fsum(work * probability for (_, work), probability in joint.items())
    jarzynski_average = math.fsum(
        probability * math.exp(-beta * work) for (_, work), probability in joint.items()
    )
    free_energy_change = _free_energy(deltas[-1], beta) - _free_energy(deltas[0], beta)
    jarzynski_rhs = math.exp(-beta * free_energy_change)
    excess_work = mean_work - free_energy_change
    final_state = tuple(
        math.fsum(probability for (state, _), probability in joint.items() if state == wanted)
        for wanted in (0, 1)
    )
    return ProtocolResult(
        mean_work=mean_work,
        free_energy_change=free_energy_change,
        jarzynski_average=jarzynski_average,
        jarzynski_rhs=jarzynski_rhs,
        excess_work=excess_work,
        entropy_production=beta * excess_work,
        normalization=normalization,
        final_state=final_state,
    )


def _linear_schedule(steps: int, final_delta: float) -> list[float]:
    return [final_delta * index / steps for index in range(steps + 1)]


@pytest.mark.parametrize("mixing", [0.0, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("steps", [1, 2, 4, 8])
def test_exact_jarzynski_equality_over_two_state_protocols(mixing: float, steps: int) -> None:
    beta = 0.75
    result = _run_protocol(_linear_schedule(steps, 6.0), beta=beta, mixing=mixing)
    assert result.normalization == pytest.approx(1.0, abs=2e-14)
    assert result.jarzynski_average == pytest.approx(result.jarzynski_rhs, rel=2e-13, abs=2e-13)
    assert result.excess_work >= -2e-13
    assert result.entropy_production >= -2e-13


def test_jarzynski_equality_holds_for_nonmonotone_protocol() -> None:
    result = _run_protocol([0.0, 2.0, -1.0, 3.0, 1.5], beta=1.25, mixing=0.35)
    assert result.normalization == pytest.approx(1.0, abs=2e-14)
    assert result.jarzynski_average == pytest.approx(result.jarzynski_rhs, rel=3e-13, abs=3e-13)
    assert result.mean_work >= result.free_energy_change - 3e-13


def test_finite_time_erasure_work_is_bounded_by_landauer() -> None:
    boltzmann = 1.0
    temperature = 1.5
    beta = 1.0 / (boltzmann * temperature)
    landauer = boltzmann * temperature * math.log(2.0)
    results = [
        _run_protocol(_linear_schedule(steps, 30.0), beta=beta, mixing=1.0) for steps in (1, 2, 4, 8, 16)
    ]
    for result in results:
        # The initial memory is maximally mixed; the final state is erased to 0.
        assert result.final_state[0] >= 1.0 - 1e-6
        assert result.mean_work >= landauer - 2e-12
        assert result.free_energy_change == pytest.approx(landauer, abs=2e-7)
        assert result.excess_work >= -2e-12
    works = [result.mean_work for result in results]
    assert all(coarse > fine for coarse, fine in pairwise(works))
    assert works[-1] - landauer < works[0] - landauer


def test_finer_schedules_reduce_excess_work_and_entropy_production() -> None:
    beta = 1.0
    results = [
        _run_protocol(_linear_schedule(steps, 20.0), beta=beta, mixing=1.0) for steps in (1, 2, 4, 8, 16, 32)
    ]
    excess = [result.excess_work for result in results]
    production = [result.entropy_production for result in results]
    assert all(value >= -2e-12 for value in excess)
    assert all(value >= -2e-12 for value in production)
    assert all(coarse > fine for coarse, fine in pairwise(excess))
    assert all(coarse > fine for coarse, fine in pairwise(production))
    for result in results:
        assert result.jarzynski_average == pytest.approx(result.jarzynski_rhs, rel=3e-13, abs=3e-13)
