"""
GoalCheck port - executable verification for autonomous goal progress.

This is the CRITICAL interface: progress is ONLY measured by running checks.
No LLM judgment, no self-assessment. A check runs and produces evidence.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol

from nexus.domain.entities.goal import CheckResult, Goal, GoalCheck


class GoalCheckRunner(Protocol):
    """Executes a single GoalCheck and returns a CheckResult."""

    async def run_check(self, check: GoalCheck, goal: Goal, tenant_id: str) -> CheckResult: ...


class GoalCheckRunnerPort(ABC):
    """Port for running executable goal checks."""

    @abstractmethod
    async def run_check(self, check: GoalCheck, goal: Goal, tenant_id: str) -> CheckResult:
        """Execute the check and return result with evidence."""


@dataclass
class CheckSuiteResult:
    """Result of running all checks for a goal."""

    goal_id: str
    results: tuple[CheckResult, ...]
    all_passed: bool
    any_passed: bool


class GoalCheckSuiteRunnerPort(ABC):
    """Port for running all checks for a goal (sequentially or in parallel)."""

    @abstractmethod
    async def run_all_checks(self, goal: Goal, tenant_id: str) -> CheckSuiteResult:
        """Run all declared checks for a goal."""