"""DriveKernel port - biological homeostatic deficiency and satiation interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping

from nexus.domain.entities.drive import Drive, WorldState


class DriveKernelPort(ABC):
    """
    Port for the homeostatic drive kernel.
    Measures drive deficiencies against setpoints and manages satiation.
    """

    @abstractmethod
    def read_deficiencies(self, state: WorldState) -> Mapping[str, float]:
        """Compute current deficiency urgency for all drives (floored at 0)."""

    @abstractmethod
    def get_satiation(self) -> Mapping[str, float]:
        """Return current satiation gains [0, 1] for all drives."""

    @abstractmethod
    def record_contribution(self, drive_name: str, contribution: float) -> None:
        """Update satiation on goal progress/completion, rotating attention."""

    @abstractmethod
    def decay_satiation(self, elapsed_seconds: float) -> None:
        """Decay satiation gains over time so urgent deficiencies re-emerge."""

    @abstractmethod
    def get_drives(self) -> Mapping[str, Drive]:
        """Return active registered drives."""
