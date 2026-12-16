"""Domain drive entities - homeostatic regulation kernel for autonomous selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping
from uuid import uuid4

from nexus.domain.value_objects.clock import utc_now


@dataclass(frozen=True)
class WorldState:
    """Snapshot of measured environment state used by drive value functions."""

    verified_success_rates: Mapping[str, float] = field(default_factory=dict)  # family -> success rate
    solved_task_families: frozenset[str] = field(default_factory=frozenset)
    spend_per_success: float = 0.0
    reducible_model_error: float = 0.0
    irreducible_noise: float = 0.0
    active_goals_count: int = 0
    recent_rpe_trend: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Drive:
    """
    A biological-grounded drive: a deficiency with a setpoint, measured value function,
    and satiation gain.
    """

    name: str
    setpoint: float
    value: Callable[[WorldState], float]
    deficiency: Callable[[float, float], float]  # (measured_value, setpoint) -> float >= 0
    satiation: float = 1.0                       # gain in [0, 1], decays when satisfied
    learnability: Callable[[WorldState], float] = field(default_factory=lambda: (lambda s: 1.0))

    def compute_deficiency(self, state: WorldState) -> float:
        """
        Compute current deficiency urgency.
        Floors at 0 beyond setpoint (a satisfied drive contributes zero urgency).
        Multiplied by satiation gain.
        """
        measured = self.value(state)
        raw_def = self.deficiency(measured, self.setpoint)
        urgency = max(0.0, raw_def) * max(0.0, min(1.0, self.satiation))
        learn_factor = max(0.0, min(1.0, self.learnability(state)))
        return urgency * learn_factor


@dataclass(frozen=True)
class Affordance:
    """An actionable option present in the environment or agent toolset."""

    id: str
    action_type: str        # e.g. "tool", "workflow", "repair", "probe"
    target: str             # e.g. "pytest::test_foo", "tool::csv_query"
    params: Mapping[str, Any] = field(default_factory=dict)
    cost_estimate: float = 1.0


@dataclass(frozen=True)
class Forecast:
    """Expected outcome and calibrated uncertainty for a candidate goal."""

    expected_outcome: float                  # predicted outcome/improvement [0, 1]
    uncertainty: float                       # calibrated uncertainty [0, 1]
    horizon_steps: int = 1
    trajectory: tuple[float, ...] = ()       # expected progress curve across steps


@dataclass(frozen=True)
class EvidenceRef:
    """Append-only reference to an externally verified outcome."""

    ref_id: str = field(default_factory=lambda: str(uuid4()))
    kind: str = "check_result"               # "check_result", "audit_log", "sandbox_run"
    detail: str = ""
    ts: datetime = field(default_factory=utc_now)
