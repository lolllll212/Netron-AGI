"""
GoalGenerator port - autonomous goal invention from patterns, dreams, and synthesis.

This is the core interface for systems that invent their own subgoals, evaluate
progress, and pivot without human reward signals. Implementations use LLMs to
analyze memory, dream simulations, and pattern insights to propose new goals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

from nexus.domain.entities.goal import Goal, GoalEvaluation, GoalOrigin, GoalProposal, GoalPriority


class GoalGenerator(Protocol):
    """Generates goal proposals from autonomous sources."""

    async def generate_from_patterns(
        self, tenant_id: str, owner_id: str, limit: int = 3
    ) -> list[GoalProposal]: ...

    async def generate_from_dreams(
        self, tenant_id: str, owner_id: str, limit: int = 3
    ) -> list[GoalProposal]: ...

    async def generate_subgoals(
        self, parent_goal: Goal, tenant_id: str, limit: int = 5
    ) -> list[GoalProposal]: ...

    async def generate_from_synthesis(
        self, tenant_id: str, owner_id: str, limit: int = 3
    ) -> list[GoalProposal]: ...


class GoalEvaluator(Protocol):
    """Evaluates goal progress and decides whether to pivot."""

    async def evaluate(self, goal: Goal, tenant_id: str) -> GoalEvaluation: ...

    async def should_continue(self, goal: Goal, tenant_id: str) -> bool: ...


class GoalGeneratorPort(ABC):
    """Port for autonomous goal generation - implemented by application layer."""

    @abstractmethod
    async def generate_from_patterns(
        self, tenant_id: str, owner_id: str, limit: int = 3
    ) -> list[GoalProposal]:
        """Generate goals from PatternDetectionUseCase insights."""

    @abstractmethod
    async def generate_from_dreams(
        self, tenant_id: str, owner_id: str, limit: int = 3
    ) -> list[GoalProposal]:
        """Generate goals from DreamSessionUseCase simulation findings."""

    @abstractmethod
    async def generate_subgoals(
        self, parent_goal: Goal, tenant_id: str, limit: int = 5
    ) -> list[GoalProposal]:
        """Decompose a parent goal into autonomous subgoals."""

    @abstractmethod
    async def generate_from_synthesis(
        self, tenant_id: str, owner_id: str, limit: int = 3
    ) -> list[GoalProposal]:
        """Generate goals from EntitySynthesisUseCase consolidated concepts."""


class GoalEvaluatorPort(ABC):
    """Port for autonomous goal evaluation and pivot decisions."""

    @abstractmethod
    async def evaluate(self, goal: Goal, tenant_id: str) -> GoalEvaluation:
        """Assess progress on a goal, return score and pivot recommendation."""

    @abstractmethod
    async def should_continue(self, goal: Goal, tenant_id: str) -> bool:
        """Return True if the goal should continue receiving budget."""

    @abstractmethod
    async def propose_pivot(self, goal: Goal, evaluation: GoalEvaluation, tenant_id: str) -> GoalProposal | None:
        """Generate a pivot proposal when evaluation suggests a direction change."""