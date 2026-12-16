"""
Subcortex ports - interfaces for continuous background thinking.

These ports abstract the subconscious loops (dreaming, pattern detection, synthesis)
so the application layer can depend on abstractions, not concrete implementations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol

from nexus.domain.entities.concept import Concept
from nexus.domain.entities.memory import Memory


@dataclass
class PatternInsight:
    pattern: str
    evidence_count: int
    recommendation: str = ""


@dataclass
class PatternDetectionResult:
    insights: list[PatternInsight] = field(default_factory=list)


class PatternDetectionUseCase(Protocol):
    """Find recurring structures across recent memory."""

    async def run(self, limit: int = 100) -> PatternDetectionResult: ...


class PatternDetectionPort(ABC):
    """Port for pattern detection use case."""

    @abstractmethod
    async def run(self, limit: int = 100) -> PatternDetectionResult: ...


@dataclass
class CompressionResult:
    memories_processed: int = 0
    concepts_created: int = 0
    concepts_merged: int = 0


@dataclass
class PruningResult:
    vectors_pruned: int = 0
    synapses_pruned: int = 0


@dataclass
class SimulationResult:
    problems_identified: int = 0
    solutions_verified: list = field(default_factory=list)


@dataclass
class ConsolidationResult:
    concepts_reinforced: int = 0
    emotional_tags_added: int = 0


@dataclass
class DreamSessionResult:
    session_id: str
    compression: CompressionResult | None = None
    pruning: PruningResult | None = None
    simulation: SimulationResult | None = None
    consolidation: ConsolidationResult | None = None


class DreamSessionUseCase(Protocol):
    """The full dreaming cycle, run nightly."""

    async def run(self, emotional_intensity: float = 0.0, tenant_id: str = "default") -> DreamSessionResult: ...


class DreamSessionPort(ABC):
    """Port for dream session use case."""

    @abstractmethod
    async def run(self, emotional_intensity: float = 0.0, tenant_id: str = "default") -> DreamSessionResult: ...


class EntitySynthesisUseCase(Protocol):
    """Background entity extraction + graph enrichment."""

    async def synthesize(self, payload: dict) -> list[Concept]: ...

    async def run(self, tenant_id: str = "default") -> list[Concept]: ...


class EntitySynthesisPort(ABC):
    """Port for entity synthesis use case."""

    @abstractmethod
    async def synthesize(self, payload: dict) -> list[Concept]: ...

    @abstractmethod
    async def run(self, tenant_id: str = "default") -> list[Concept]: ...