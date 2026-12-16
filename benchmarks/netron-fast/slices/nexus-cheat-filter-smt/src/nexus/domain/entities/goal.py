"""Domain goal entity - autonomous objectives NEXUS pursues on its own."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Literal
from uuid import uuid4

from nexus.domain.value_objects.clock import utc_now


class GoalStatus(Enum):
    """Lifecycle states of a goal."""

    PROPOSED = "proposed"          # created, awaiting screening
    SCREENED = "screened"          # passed verifiability/value/redundancy gates
    SHADOWED = "shadowed"          # shadow mode: logged only, not executed
    APPROVED = "approved"          # human/admin approved for execution
    CRAVING = "craving"            # high urgency, no actionable affordance (never executed)
    SEEKING = "seeking"            # urgency + affordance present (only executing state)
    ACTIVE = "active"              # backwards-compatible synonym for SEEKING
    PAUSED = "paused"              # low urgency or externally blocked, subject to decay
    BLOCKED = "blocked"            # needs human input / budget exhausted (legacy)
    STALLED = "stalled"            # progress < threshold for N consecutive evaluations
    PIVOTED = "pivoted"            # superseded by a pivot goal (terminal)
    COMPLETED = "completed"        # achieved target
    ACHIEVED = "achieved"          # synonym for completed
    FAILED = "failed"              # check failed definitively
    HABITUATED = "habituated"      # salience below epsilon, pruned without ceremony
    ABANDONED = "abandoned"        # TTL expired or pivot budget exhausted
    CANCELLED = "cancelled"        # explicit human cancellation


class GoalPriority(Enum):
    """Urgency ranking, drives scheduling order."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


class StepStatus(Enum):
    """Lifecycle states of a single goal step."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class GoalOrigin(Enum):
    """Source of a goal - tracks autonomous vs human-initiated."""

    HUMAN = "human"
    PATTERN_DETECTION = "pattern_detection"
    DREAM_SIMULATION = "dream_simulation"
    ENTITY_SYNTHESIS = "entity_synthesis"
    SELF_GENERATED = "self_generated"
    # SUBGOAL removed - use parent_goal_id instead (orthogonal to origin)


@dataclass(frozen=True)
class GoalCheck:
    """
    The only thing allowed to produce progress evidence.
    Executable: pytest id, SQL query, predicate function, tool call spec.
    """

    kind: Literal["verifier", "metric", "gate"]
    spec: str                    # executable identifier
    baseline: float              # value at goal creation
    target: float                # success threshold
    forecast: tuple[float, ...] = ()  # expected trajectory per evaluation window
    weight: float = 1.0          # relative importance when multiple checks
    forecast_curve: tuple[float, ...] = ()
    ttl: datetime | None = None  # expires the check, not the goal


@dataclass(frozen=True)
class CheckResult:
    """Outcome of executing a single GoalCheck."""

    check: GoalCheck
    observed: float
    passed: bool
    executed_at: datetime = field(default_factory=utc_now)
    evidence_ref: str = ""       # e.g., pytest run ID, log line, artifact hash


@dataclass(frozen=True)
class PredictionError:
    """
    Reward prediction error (RPE): difference between world model forecast
    at commitment time and observed verified outcome (§4.1).
    """

    goal_id: str
    predicted: float            # forecast at commitment time
    observed: float             # verified outcome, post-hoc
    horizon: int                # steps from commitment to observation
    rpe: float                  # observed - predicted
    uncertainty: float = 0.0    # model's own, calibrated
    evidence_refs: tuple[str, ...] = ()


@dataclass
class GoalEvaluation:
    """
    Result of evaluating progress on a goal.
    Progress is DERIVED from check outcomes + forecast comparison, never asserted.
    """

    goal_id: str
    check_results: tuple[CheckResult, ...] = ()
    progress: float = 0.0                   # weighted aggregate of check outcomes
    observed_vs_forecast: float = 0.0       # calibration: how far off prediction
    recommendation: Literal["continue", "replan", "pivot", "abandon"] = "continue"
    rationale: str = ""
    evidence_refs: tuple[str, ...] = ()
    errors: tuple[PredictionError, ...] = ()  # Reward Prediction Errors
    residual_trend: float = 0.0             # slope of |rpe| over window
    state_change: bool = True               # did any verified fact change?
    evaluated_at: datetime = field(default_factory=utc_now)

    def __post_init__(self):
        # Invariant T2: Evaluation must have executed check results or errors
        if not self.check_results and not self.errors and self.recommendation != "abandon":
            raise ValueError("GoalEvaluation requires at least one CheckResult or PredictionError")


@dataclass
class GoalStep:
    """A single bounded unit of work within a goal's plan."""

    description: str
    status: StepStatus = StepStatus.PENDING
    tool: str | None = None
    output: str | None = None
    error: str | None = None


@dataclass
class GoalEvent:
    """Append-only audit entry in a goal's lifecycle ledger."""

    kind: str
    detail: str
    actor: str = "system"
    ts: datetime = field(default_factory=utc_now)


@dataclass
class GoalProposal:
    """
    A candidate goal before formal creation - allows evaluation without commitment.
    Represents the triple: (drive deficiency x affordance x forecast) with checks (§3.2).
    """

    statement: str
    origin: GoalOrigin
    tenant_id: str
    owner_id: str
    suggested_budget: int
    priority: GoalPriority = GoalPriority.NORMAL
    drive: str = "competence"
    salience: float = 1.0
    affordance_id: str | None = None
    rationale: str = ""
    parent_goal_id: str | None = None
    metadata: dict = field(default_factory=dict)
    checks: tuple[GoalCheck, ...] = field(default_factory=tuple)  # required at proposal
    ttl_days: int = 30
    pivot_budget: int = 2  # max pivots allowed

    def __post_init__(self):
        if not self.checks:
            raise ValueError("GoalProposal must declare at least one GoalCheck")
        if self.suggested_budget < 1:
            raise ValueError("suggested_budget must be >= 1")
        if self.ttl_days < 1:
            raise ValueError("ttl_days must be >= 1")

    @property
    def id(self) -> str:
        if not hasattr(self, "_id"):
            object.__setattr__(self, "_id", str(uuid4()))
        return self._id

    @property
    def created_at(self) -> datetime:
        if not hasattr(self, "_created_at"):
            object.__setattr__(self, "_created_at", utc_now())
        return self._created_at

    def to_goal(self, requires_approval: bool = True) -> Goal:
        """Convert proposal to a formal Goal entity."""
        return Goal(
            statement=self.statement,
            tenant_id=self.tenant_id,
            owner_id=self.owner_id,
            budget_units=self.suggested_budget,
            priority=self.priority,
            requires_approval=requires_approval,
            origin=self.origin,
            parent_goal_id=self.parent_goal_id,
            checks=self.checks,
            ttl_days=self.ttl_days,
            pivot_budget=self.pivot_budget,
            metadata=self.metadata,
            drive=self.drive,
            salience=self.salience,
            affordance_id=self.affordance_id,
        )


@dataclass
class Goal:
    """
    A persistent autonomous objective, bounded by budget and guarded by policy.
    Progress measured ONLY by executable checks.
    """

    statement: str
    tenant_id: str
    owner_id: str
    budget_units: int
    id: str = field(default_factory=lambda: str(uuid4()))
    status: GoalStatus = GoalStatus.PROPOSED
    priority: GoalPriority = GoalPriority.NORMAL
    budget_spent: int = 0
    max_cost_per_step: float = 1.0
    requires_approval: bool = True
    approved_by: str | None = None
    approved_at: datetime | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    deadline: datetime | None = None
    plan: list[GoalStep] = field(default_factory=list)
    result: str | None = None
    history: list[GoalEvent] = field(default_factory=list)

    # Autonomous fields
    origin: GoalOrigin = GoalOrigin.HUMAN
    parent_goal_id: str | None = None
    checks: tuple[GoalCheck, ...] = field(default_factory=tuple)
    ttl_days: int = 30
    pivot_budget: int = 2
    pivots_used: int = 0
    metadata: dict = field(default_factory=dict)
    drive: str = "competence"
    salience: float = 1.0
    affordance_id: str | None = None

    # Evaluation tracking
    last_evaluation: GoalEvaluation | None = None
    consecutive_stalls: int = 0

    def habituate(self, decay: float = 0.85, rpe_positive: float = 0.0, eta: float = 0.1) -> float:
        """
        Salience decay under repeated non-reinforcement (§4.3):
        salience <- salience * decay * (1 + eta * rpe+)
        """
        self.salience = max(0.0, self.salience * decay * (1.0 + eta * max(0.0, rpe_positive)))
        if self.salience < 0.05 and self.status in (GoalStatus.ACTIVE, GoalStatus.SEEKING, GoalStatus.PAUSED, GoalStatus.STALLED):
            self.status = GoalStatus.HABITUATED
            self.log("habituated", f"salience collapsed below epsilon ({self.salience:.4f})")
        return self.salience

    @property
    def budget_remaining(self) -> int:
        return max(0, self.budget_units - self.budget_spent)

    @property
    def has_budget(self) -> bool:
        return self.budget_spent < self.budget_units

    @property
    def is_expired(self) -> bool:
        now = utc_now()
        if self.deadline is not None and now >= self.deadline:
            return True
        if self.ttl_days <= 0:
            return False
        expiry = self.created_at + timedelta(days=self.ttl_days)
        return now >= expiry

    @property
    def can_pivot(self) -> bool:
        return self.pivots_used < self.pivot_budget and self.status not in (
            GoalStatus.COMPLETED, GoalStatus.FAILED, GoalStatus.ABANDONED, GoalStatus.PIVOTED
        )

    def log(self, kind: str, detail: str, actor: str = "system") -> None:
        self.history.append(GoalEvent(kind=kind, detail=detail, actor=actor))
        self.updated_at = utc_now()

    def mark_active(self, approved_by: str | None = None) -> None:
        self.status = GoalStatus.ACTIVE
        if approved_by:
            self.approved_by = approved_by
            self.approved_at = utc_now()
        self.log("approved" if approved_by else "activated", f"activated by {approved_by or 'system'}")

    def mark_blocked(self, reason: str) -> None:
        self.status = GoalStatus.BLOCKED
        self.log("blocked", reason)

    def mark_completed(self, result: str) -> None:
        self.status = GoalStatus.COMPLETED
        self.result = result
        self.log("completed", result[:200])

    def mark_failed(self, reason: str) -> None:
        self.status = GoalStatus.FAILED
        self.log("failed", reason[:200])

    def mark_stalled(self, reason: str) -> None:
        self.status = GoalStatus.STALLED
        self.consecutive_stalls += 1
        self.log("stalled", reason)

    def mark_pivoted(self, pivot_goal_id: str) -> None:
        """Called when this goal is superseded by a pivot."""
        self.status = GoalStatus.PIVOTED
        self.log("pivoted", f"superseded by goal {pivot_goal_id}")

    def cancel(self, actor: str) -> None:
        if self.status in (GoalStatus.COMPLETED, GoalStatus.FAILED, GoalStatus.CANCELLED, GoalStatus.ABANDONED, GoalStatus.PIVOTED):
            raise ValueError(f"Cannot cancel goal in state {self.status.value}")
        self.status = GoalStatus.CANCELLED
        self.log("cancelled", f"cancelled by {actor}", actor=actor)

    def spend(self, units: int = 1) -> bool:
        """Consume budget. Returns False if the budget would be exceeded."""
        if self.budget_spent + units > self.budget_units:
            return False
        self.budget_spent += units
        self.log("budget_decremented", f"spent {units} unit(s)")
        return True

    def record_evaluation(self, evaluation: GoalEvaluation) -> None:
        """Store evaluation and update stall counter."""
        self.last_evaluation = evaluation
        if evaluation.recommendation == "continue":
            self.consecutive_stalls = 0
        elif evaluation.recommendation in ("pivot", "abandon"):
            self.consecutive_stalls += 1
        self.updated_at = utc_now()


@dataclass
class CycleRecord:
    """Persistent record of a completed autonomous cycle for idempotency."""

    source: str
    period_start: float
    period_end: float
    goals_created: int
    idempotency_key: str