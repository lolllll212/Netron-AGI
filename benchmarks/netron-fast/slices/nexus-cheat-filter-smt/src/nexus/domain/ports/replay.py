"""ReplayBuffer port - reverse surprise-prioritized replay for consolidation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Sequence


@dataclass(frozen=True)
class ReplayItem:
    """A single episode step in the replay buffer with associated RPE."""

    item_id: str
    goal_id: str
    step_index: int
    state_before: Any
    action: Any
    state_after: Any
    rpe: float                     # signed prediction error
    abs_rpe: float                 # surprise priority |rpe|


class ReplayBufferPort(ABC):
    """
    Port for episodic replay buffer.
    Supports backwards credit assignment and surprise (|RPE|) prioritization (§6.2).
    """

    @abstractmethod
    def add(self, item: ReplayItem) -> None:
        """Add an observed transition to the buffer."""

    @abstractmethod
    def sample(
        self,
        *,
        n: int,
        reverse: bool = True,
        priority: Literal["rpe", "uniform"] = "rpe",
    ) -> Sequence[ReplayItem]:
        """
        Sample transitions backwards from outcome, weighted by |RPE|.
        """

    @abstractmethod
    def size(self) -> int:
        """Return number of stored transitions."""
