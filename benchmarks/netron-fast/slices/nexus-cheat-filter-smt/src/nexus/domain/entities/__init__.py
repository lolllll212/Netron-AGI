"""Domain entities - pure Python business objects with zero dependencies."""

from nexus.domain.entities.drive import (
    Affordance,
    Drive,
    EvidenceRef,
    Forecast,
    WorldState,
)
from nexus.domain.entities.goal import (
    CheckResult,
    Goal,
    GoalCheck,
    GoalEvaluation,
    GoalEvent,
    GoalOrigin,
    GoalPriority,
    GoalProposal,
    GoalStatus,
    GoalStep,
    PredictionError,
    StepStatus,
)
from nexus.domain.entities.workspace import CurrentWorkspace, WorkspaceCandidate

__all__ = [
    "Affordance",
    "CheckResult",
    "CurrentWorkspace",
    "Drive",
    "EvidenceRef",
    "Forecast",
    "Goal",
    "GoalCheck",
    "GoalEvaluation",
    "GoalEvent",
    "GoalOrigin",
    "GoalPriority",
    "GoalProposal",
    "GoalStatus",
    "GoalStep",
    "PredictionError",
    "StepStatus",
    "WorkspaceCandidate",
    "WorldState",
]
