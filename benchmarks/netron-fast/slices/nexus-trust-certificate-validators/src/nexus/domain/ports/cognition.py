"""
Cognition ports - abstractions for the subcortical control loops.

These keep the application layer decoupled from concrete storage:
- CorticalColumnRegistry persists the hexagon columns (weights, valence).
- ActionPolicyStore persists the reinforcement-learning policy (Q-values)
  plus per state-action outcome traces used to measure RL improvement over
  time (e.g. bottom-to-advance progress across a 48-hour window).

Concrete implementations (in-memory, Redis, Neo4j) live in infrastructure.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from nexus.domain.entities.cortex import CorticalColumn


class CorticalColumnRegistry(ABC):
    """Storage for cortical hexagon columns."""

    @abstractmethod
    async def upsert(self, column: CorticalColumn) -> None: ...

    @abstractmethod
    async def get(self, column_id: str) -> CorticalColumn | None: ...

    @abstractmethod
    async def list_all(self) -> list[CorticalColumn]: ...

    @abstractmethod
    async def get_or_create(self, name: str, **kwargs) -> CorticalColumn: ...


class ActionPolicyStore(ABC):
    """Reinforcement-learning policy table: state-action Q-values.

    Beyond the Q-table, the store records every state-action outcome trace
    (reward + timestamp) so the system can measure how much Nexus has
    improved from a cold start ("bottom") to an advanced policy ("advance")
    over a rolling window such as 48 hours.
    """

    @abstractmethod
    async def get_value(self, state_key: str, action_id: str) -> float: ...

    @abstractmethod
    async def set_value(self, state_key: str, action_id: str, value: float) -> None: ...

    @abstractmethod
    async def get_state(self, state_key: str) -> dict[str, float]: ...

    @abstractmethod
    async def reset(self, state_key: str) -> None: ...

    # ------------------------------------------------------------------ #
    #  RL outcome tracing (improvement measurement)
    # ------------------------------------------------------------------ #

    @abstractmethod
    async def record_outcome(
        self,
        state_key: str,
        action_id: str,
        reward: float,
        *,
        succeeded: bool,
        occurred_at: datetime | None = None,
        context: dict[str, Any] | None = None,
    ) -> None: ...

    @abstractmethod
    async def improvement_metrics(
        self,
        *,
        window_hours: int = 48,
        from_timestamp: datetime | None = None,
        to_timestamp: datetime | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def recent_outcomes(
        self,
        *,
        window_hours: int = 48,
        limit: int = 200,
    ) -> list[dict[str, Any]]: ...
