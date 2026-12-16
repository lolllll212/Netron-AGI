"""Goal selection ports - candidate affordance sourcing and basal ganglia arbitration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Sequence

from nexus.domain.entities.goal import Goal, GoalProposal
from nexus.domain.ports.world_model import PredictiveModelPort


class GoalCandidateSourcePort(ABC):
    """
    An evidence channel feeding candidate goal proposals into the selection circuit.
    Examples: pattern detection, dreaming simulations, entity synthesis, affordance scans.
    """

    @abstractmethod
    async def candidates(self, *, limit: int = 5) -> Sequence[GoalProposal]:
        """Produce candidate proposals bounded by drive and affordance."""


class GoalSelectorPort(ABC):
    """
    Arbitration circuit (Basal Ganglia):
    Selects one candidate goal to enter SEEKING state, gated by cost,
    biased by drive urgency x expected gain x salience, with lateral inhibition (§5).
    """

    @abstractmethod
    def select(
        self,
        goals: Sequence[Goal],
        drives: Mapping[str, float],
        world_model: PredictiveModelPort,
        remaining_budget_share: float,
    ) -> Goal | None:
        """
        Select winner. Returns None when no goal is worth pursuing (agent idles).
        """
