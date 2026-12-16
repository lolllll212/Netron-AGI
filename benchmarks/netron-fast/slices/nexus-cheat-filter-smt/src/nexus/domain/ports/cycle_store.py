"""
CycleStore port - persistent storage for autonomous cycle records.

Provides idempotency for autonomous goal cycles and missed-cycle reconciliation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

from nexus.domain.entities.goal import CycleRecord


class CycleStore(Protocol):
    """Interface for storing and retrieving cycle records."""

    async def get_last_completed(self, source: str) -> float | None: ...

    async def exists(self, idempotency_key: str) -> bool: ...

    async def record(self, record: CycleRecord) -> None: ...


class CycleStorePort(ABC):
    """Port for cycle store implementations."""

    @abstractmethod
    async def get_last_completed(self, source: str) -> float | None:
        """Get timestamp of last completed cycle for a source."""

    @abstractmethod
    async def exists(self, idempotency_key: str) -> bool:
        """Check if a cycle with this idempotency key already exists."""

    @abstractmethod
    async def record(self, record: CycleRecord) -> None:
        """Record a completed cycle."""