"""PredictiveModel port - forward world model for outcome forecasting and uncertainty."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from nexus.domain.entities.drive import Forecast, WorldState
from nexus.domain.entities.goal import Goal


class PredictiveModelPort(ABC):
    """
    World model port:
    V̂: (state, goal) -> (expected outcome, calibrated uncertainty)
    M̂: (state, action) -> (next state, outcome)
    """

    @abstractmethod
    def forecast(self, state: WorldState, goal: Goal) -> Forecast:
        """Forecast expected outcome and uncertainty for a goal."""

    @abstractmethod
    def uncertainty(self, state: WorldState, goal: Goal) -> float:
        """Calibrated epistemic uncertainty in [0, 1]."""

    @abstractmethod
    def update(self, transition: tuple[Any, Any, Any], rpe: float) -> None:
        """
        Update world model from verified reward prediction error.
        Includes updates from abandoned goals (refutations).
        """
