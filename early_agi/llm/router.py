"""Dual-tier routing: Fast Executor for CRYSTALLIZE, Deep Reasoner for SHIFT."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.adaptation.co_adaptation import AutonomyProfile
from ..core.adaptation.constraints import CegisSession, counterexamples_from_failure
from ..core.adaptation.directives import AdaptationDirective, DirectivePool
from ..core.cold_sink import canonical_json
from ..core.kernel import ShiftArtifact
from .client import LLMUnavailable, OpenAICompatibleClient

__all__ = [
    "AdaptationDirective",
    "DirectivePool",
    "DualTierRouter",
    "Edit",
    "Router",
    "RouterError",
    "ScriptedRouter",
    "TurnProposal",
    "is_safe_relative",
    "parse_shift",
    "parse_turn",
]

EXECUTOR_SYSTEM = """You are the FAST EXECUTOR of a code-repair kernel.

Emit at most a few surgical file edits that reduce the entropy of the task.
Rules:
- Never invent paths. Only edit files listed in "files"; the parser also enforces this.
- Return complete file contents, not diffs.
- Obey "writes_locked": when it is true, return {"edits": [], "rationale": "writes isolated"}.
- Respond with JSON only, shaped exactly:
{"edits": [{"path": "relative/path.py", "content": "..."}], "rationale": "..."}
"""

REASONER_SYSTEM = """You are the DEEP REASONER of a code-repair kernel.

Local patching has stalled or the coupling is volume-law. You may NOT patch.
Produce exactly one coordinate shift as JSON:
{"kind": "decomposition", "payload": {"steps": ["...", "..."]}, "rationale": "..."}
{"kind": "invariant", "payload": {"check": "<python expression that must stay true>"}, "rationale": "..."}
{"kind": "new_operator", "payload": {"name": "<identifier>", "source": "<python source defining it>"}, "rationale": "..."}
Choose the smallest artefact that actually disentangles the coupling.
"""


def _profile_system(
    system: str,
    profile: AutonomyProfile | None,
    directive: AdaptationDirective | None = None,
) -> str:
    """Compose a live SQLite directive and implicit user preferences."""
    sections = [system]
    if directive is not None:
        sections.append(
            f"Live evolved adaptation policy (adapt, do not restate):\n{directive.system_directive()}"
        )
    if profile is not None:
        data = profile.as_dict()
        sections.append(
            "Live user co-adaptation profile (adapt, do not restate):\n"
            f"- patch granularity: {data['patch_granularity']}\n"
            f"- probe before edit: {str(data['probe_before_edit']).lower()}\n"
            f"- rationale style: {data['rationale_style']}\n"
            f"- observed accept rate: {data['accept_rate']}\n"
        )
    return "\n\n".join(sections)


class RouterError(RuntimeError):
    """The model produced something the loop cannot use."""


class Router(Protocol):
    def execute(self, brief: Mapping[str, Any]) -> TurnProposal: ...

    def reason(self, brief: Mapping[str, Any]) -> ShiftArtifact: ...


@dataclass(frozen=True)
class Edit:
    path: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"path": self.path, "content": self.content}


@dataclass(frozen=True)
class TurnProposal:
    edits: tuple[Edit, ...] = ()
    rationale: str = ""
    rejected: tuple[Mapping[str, Any], ...] = ()
    tokens: int = 0
    latency_ms: float = 0.0
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(edit.path for edit in self.edits)

    def as_dict(self) -> dict[str, Any]:
        return {
            "edits": [edit.as_dict() for edit in self.edits],
            "rationale": self.rationale,
            "rejected": list(self.rejected),
            "tokens": self.tokens,
            "latency_ms": round(self.latency_ms, 3),
        }


def is_safe_relative(path: str) -> bool:
    if not path or path.startswith(("/", "\\")) or ":" in path.split("/")[0]:
        return False
    parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    return bool(parts) and ".." not in parts


_is_safe_relative = is_safe_relative


def parse_turn(
    data: Any,
    *,
    tokens: int = 0,
    latency_ms: float = 0.0,
    allowed_paths: Sequence[str] | None = None,
) -> TurnProposal:
    """Validate a fast-tier response into a proposal."""
    if isinstance(data, list):
        data = {"edits": data}
    if not isinstance(data, Mapping):
        raise RouterError(f"executor returned {type(data).__name__}, expected an object")

    raw_edits = data.get("edits")
    if raw_edits is None and "path" in data and "content" in data:
        raw_edits = [data]
    raw_edits = raw_edits or []
    if not isinstance(raw_edits, Sequence) or isinstance(raw_edits, (str, bytes)):
        raise RouterError("'edits' must be a list")

    allowed = set(allowed_paths) if allowed_paths is not None else None
    edits: list[Edit] = []
    rejected: list[Mapping[str, Any]] = []
    for item in raw_edits:
        if not isinstance(item, Mapping):
            rejected.append({"reason": "edit is not an object", "item": str(item)[:120]})
            continue
        path, content = item.get("path"), item.get("content")
        if not isinstance(path, str) or not isinstance(content, str):
            rejected.append({"reason": "edit needs string 'path' and 'content'", "path": path})
            continue
        if not is_safe_relative(path):
            rejected.append({"reason": "path is not a safe relative path", "path": path})
            continue
        if allowed is not None and path not in allowed:
            rejected.append({"reason": "path is not in the declared edit allowlist", "path": path})
            continue
        edits.append(Edit(path=path, content=content))

    rationale = data.get("rationale", "")
    return TurnProposal(
        edits=tuple(edits),
        rationale=str(rationale)[:2000],
        rejected=tuple(rejected),
        tokens=int(tokens),
        latency_ms=float(latency_ms),
        raw=dict(data),
    )


def parse_shift(data: Any, *, tokens: int = 0, latency_ms: float = 0.0) -> ShiftArtifact:
    """Validate a deep-tier response into a shift artefact."""
    if not isinstance(data, Mapping):
        raise RouterError(f"reasoner returned {type(data).__name__}, expected an object")
    artifact = ShiftArtifact.from_mapping(data)
    artifact = ShiftArtifact(
        kind=artifact.kind,
        payload=artifact.payload,
        rationale=artifact.rationale,
        tokens=int(tokens),
        latency_ms=float(latency_ms),
    )
    ok, detail = artifact.validate()
    if not ok:
        raise RouterError(f"rejected coordinate shift: {detail}")
    return artifact


class _CegisRouterMixin:
    """Bounded counterexample-guided repair shared by live and scripted routers."""

    def _init_cegis(self, max_rounds: int) -> None:
        self.cegis_session = CegisSession(max_rounds=max_rounds)

    @staticmethod
    def _with_hard_constraints(brief: Mapping[str, Any]) -> dict[str, Any]:
        raw = brief.get("counterexamples", ())
        if not raw:
            return dict(brief)
        examples = [example for item in raw for example in counterexamples_from_failure(item)]
        constraints = list(brief.get("hard_constraints", ()))
        for example in examples:
            if example.constraint not in constraints:
                constraints.append(example.constraint)
        return {**brief, "hard_constraints": constraints[-8:]}

    def execute_cegis(self, brief: Mapping[str, Any], evaluate: Any) -> TurnProposal:
        """Execute/repair until green, repeated failure, or <=3 CEGIS rounds."""

        current = dict(brief)
        while True:
            proposal = self.execute(current)
            failure = evaluate(proposal)
            if failure is None or failure is True:
                return proposal
            examples = counterexamples_from_failure(failure)
            unique = self.cegis_session.register(examples)
            if not unique:
                raise RouterError("CEGIS stopped: repeated counterexample or exhausted round budget")
            current = self._with_hard_constraints({**current, "counterexamples": unique})
            current["cegis_round"] = self.cegis_session.rounds


class DualTierRouter(_CegisRouterMixin):
    """Fast tier for execution, deep tier for reframing."""

    def __init__(
        self,
        fast: OpenAICompatibleClient,
        deep: OpenAICompatibleClient,
        *,
        directive_pool: DirectivePool | None = None,
        max_cegis_rounds: int = 3,
    ) -> None:
        self.fast = fast
        self.deep = deep
        self._init_cegis(max_cegis_rounds)
        self.user_profile: AutonomyProfile | None = None
        self.directive_pool = directive_pool or DirectivePool()

    def set_user_profile(self, profile: AutonomyProfile | None) -> None:
        """Receive the live implicit user model from the session."""
        self.user_profile = profile

    def set_directive_pool(self, pool: DirectivePool) -> None:
        self.directive_pool = pool

    def active_directive(self) -> AdaptationDirective:
        return self.directive_pool.active()

    def record_directive_outcome(self, eta_cog: float, *, held_out: bool = False) -> None:
        self.directive_pool.record(self.active_directive().directive_id, float(eta_cog), held_out=held_out)

    def evolve_directives(self, sink: Any | None = None, *, held_out: bool = True) -> dict[str, Any]:
        """Mutate top directives using ColdSink post-mortem eta_cog traces."""
        active = self.active_directive()
        if sink is not None:
            records = sink.records(
                kinds=("uv_state", "pruned_branch", "gauge_collapse", "turn_outcome", "user_feedback")
            )
            for record in records:
                payload = record.payload if isinstance(record.payload, Mapping) else {}
                value = payload.get("eta_cog", payload.get("eta", record.eta_cog))
                try:
                    eta = float(value) if value is not None else 0.0
                except (TypeError, ValueError):
                    continue
                self.directive_pool.record(active.directive_id, eta, held_out=held_out)
        return self.directive_pool.evolve()

    @classmethod
    def from_settings(cls, settings: Any = None) -> DualTierRouter:
        from ..config import Settings

        settings = settings or Settings.from_env()
        if not settings.llm_configured:
            raise LLMUnavailable(
                "live routing is disabled; set EARLY_AGI_LLM_ENABLED=1 and the model/endpoint variables"
            )
        fast = OpenAICompatibleClient.from_settings("fast", settings)
        deep = OpenAICompatibleClient.from_settings("deep", settings)
        if "integrate.api.nvidia.com" in settings.base_url:
            from .pacing import RequestPacer

            fast.pacer = deep.pacer = RequestPacer(40)
        return cls(
            fast,
            deep,
            directive_pool=DirectivePool(
                getattr(settings, "directive_path", ":memory:"),
                use_decc=(getattr(settings, "learning_mode", "legacy") == "decc"),
            ),
        )

    def execute(self, brief: Mapping[str, Any]) -> TurnProposal:
        brief = self._with_hard_constraints(brief)
        data, reply = self.fast.chat_json(self._messages(EXECUTOR_SYSTEM, brief))
        allowed = brief.get("files") if isinstance(brief, Mapping) else None
        return parse_turn(
            data,
            tokens=reply.tokens,
            latency_ms=reply.latency_ms,
            allowed_paths=allowed,
        )

    def reason(self, brief: Mapping[str, Any]) -> ShiftArtifact:
        brief = self._with_hard_constraints(brief)
        data, reply = self.deep.chat_json(self._messages(REASONER_SYSTEM, brief))
        return parse_shift(data, tokens=reply.tokens, latency_ms=reply.latency_ms)

    def _messages(self, system: str, brief: Mapping[str, Any]) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": _profile_system(system, self.user_profile, self.active_directive()),
            },
            {"role": "user", "content": canonical_json(brief)},
        ]


class ScriptedRouter(_CegisRouterMixin):
    """Deterministic stand-in: the same interface, no network."""

    def __init__(
        self,
        executions: Sequence[TurnProposal | Mapping[str, Any]] = (),
        shifts: Sequence[ShiftArtifact | Mapping[str, Any]] = (),
        *,
        strict: bool = False,
        directive_pool: DirectivePool | None = None,
        max_cegis_rounds: int = 3,
    ) -> None:
        self._executions: deque[Any] = deque(executions)
        self._shifts: deque[Any] = deque(shifts)
        self._init_cegis(max_cegis_rounds)
        self.strict = strict
        self.calls: list[str] = []
        self.briefs: list[Mapping[str, Any]] = []
        self.user_profile: AutonomyProfile | None = None
        self.directive_pool = directive_pool or DirectivePool()

    def set_user_profile(self, profile: AutonomyProfile | None) -> None:
        """Accept the same live profile hook as the networked router."""
        self.user_profile = profile

    def set_directive_pool(self, pool: DirectivePool) -> None:
        self.directive_pool = pool

    def active_directive(self) -> AdaptationDirective:
        return self.directive_pool.active()

    def record_directive_outcome(self, eta_cog: float, *, held_out: bool = False) -> None:
        self.directive_pool.record(self.active_directive().directive_id, float(eta_cog), held_out=held_out)

    def evolve_directives(self, sink: Any | None = None, *, held_out: bool = True) -> dict[str, Any]:
        active = self.active_directive()
        if sink is not None:
            for record in sink.records(
                kinds=("uv_state", "pruned_branch", "gauge_collapse", "turn_outcome", "user_feedback")
            ):
                payload = record.payload if isinstance(record.payload, Mapping) else {}
                value = payload.get("eta_cog", payload.get("eta", record.eta_cog))
                try:
                    eta = float(value) if value is not None else 0.0
                except (TypeError, ValueError):
                    continue
                self.directive_pool.record(active.directive_id, eta, held_out=held_out)
        return self.directive_pool.evolve()

    def execute(self, brief: Mapping[str, Any]) -> TurnProposal:
        self.calls.append("execute")
        brief = self._with_hard_constraints(brief)
        self.briefs.append(brief)
        allowed = brief.get("files") if isinstance(brief, Mapping) else None
        if not self._executions:
            if self.strict:
                raise RouterError("no scripted execution left")
            return TurnProposal(rationale="scripted: no-op")
        item = self._executions.popleft()
        if isinstance(item, TurnProposal):
            return item
        return parse_turn(item, allowed_paths=allowed)

    def reason(self, brief: Mapping[str, Any]) -> ShiftArtifact:
        self.calls.append("reason")
        brief = self._with_hard_constraints(brief)
        self.briefs.append(brief)
        if not self._shifts:
            if self.strict:
                raise RouterError("no scripted shift left")
            return ShiftArtifact(
                kind="invariant",
                payload={"check": "True"},
                rationale="scripted: no-op reframe",
                tokens=0,
                latency_ms=0.0,
            )
        item = self._shifts.popleft()
        if isinstance(item, ShiftArtifact):
            return item
        return parse_shift(item)
