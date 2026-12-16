"""GoalEvaluator port - RPE evaluation contract (§4.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from nexus.domain.entities.goal import Goal, GoalEvaluation


class GoalEvaluatorPort(ABC):
    """
    Port for evaluating goals via verified checks and reward prediction error.
    Must cite executed checks; an evaluation with zero check errors is discarded (§4.1).
    """

    @abstractmethod
    async def evaluate(self, goal: Goal, tenant_id: str) -> GoalEvaluation:
        """
        Evaluate goal progress.
        Returns GoalEvaluation containing PredictionError items derived from executed checks.
        """
