"""The V0-V6 verification ladder and its read-only DECC schedule hook.

V0 rejects cheap cheats, V1/V2 discharge symbolic residuals, V3 checks the
effect footprint, V4/V5 produce replayable behavioral evidence, and V6 is the
trusted ``pytest_full`` oracle.  A certificate may commit when every obligation
is PROVED, or when V6 attests a PROVED candidate and no stage has produced a
concrete refutation.

The DECC hook is deliberately read-only: the ladder snapshots the scheduler's
state for provenance but never calls ``step``, ``observe``, ``upsert_edges``, or
any other mutating method.  ``ReadOnlyDeccSchedule`` is the adapter to use when
the caller has a native or Python ``DeccGraph``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from .abstract_wp import AbstractWP, WPResult
from .behavioral_v5 import BehavioralVerifier, V5Result
from .certificate import (
    Certificate,
    Obligation,
    TrustBoundaryError,
    Verdict,
    Witness,
    can_commit,
)
from .delta_ir import DeltaIR, FunctionSlice, extract_delta
from .footprint_v3 import Footprint, FootprintAnalyzer, FootprintResult
from .obligations import FORBIDDEN_EFFECTS, SpecContract, emit_obligations, run_v0
from .smt_v2 import SMTVerifier, SMTResult
from .witness_v4 import V4Result, WitnessVerifier

__all__ = [
    "LadderConfig",
    "LadderResult",
    "ReadOnlyDeccSchedule",
    "ScheduleHook",
    "StageResult",
    "VerificationLadder",
    "verify",
]

_STAGE_ORDER = ("V0", "V1", "V2", "V3", "V4", "V5", "V6")
_V4_KINDS = frozenset({"none_deref", "div_by_zero", "index_bounds", "uncaught_callee_exc"})


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _canonical(value: Any) -> str:
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), default=str)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


@runtime_checkable
class ScheduleHook(Protocol):
    """A read-only scheduler snapshot source."""

    def snapshot(self, stage: str, context: Mapping[str, Any]) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class ReadOnlyDeccSchedule:
    """Adapter that only ever asks a Decc graph for its immutable snapshot.

    Passing a graph here is not a promise that the graph is immutable; the
    adapter simply never calls a mutating DECC method.  Use ``snapshot`` (or
    ``node_state`` on older graphs) and deep-copy the result before it enters a
    certificate.
    """

    graph: Any = None
    node: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def snapshot(self, stage: str = "", context: Mapping[str, Any] | None = None) -> dict[str, Any]:
        graph = self.graph
        if graph is None:
            return {"read_only": True, "stage": stage, "graph": None}
        payload: Any = None
        if hasattr(graph, "snapshot"):
            try:
                payload = graph.snapshot()
            except Exception as exc:
                payload = {"error": f"snapshot failed: {exc}"}
        elif hasattr(graph, "node_state"):
            try:
                payload = {"node": self.node, "state": graph.node_state(self.node)}
            except Exception as exc:
                payload = {"error": f"node_state failed: {exc}"}
        elif isinstance(graph, Mapping):
            payload = dict(graph)
        else:
            payload = {"repr": repr(graph)}
        return {
            "read_only": True,
            "stage": stage,
            "context": _plain(context or {}),
            "graph": _plain(payload),
            "metadata": _plain(self.metadata),
        }

    def __call__(self, stage: str, context: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self.snapshot(stage, context)


@dataclass(frozen=True)
class LadderConfig:
    spec: SpecContract | None = None
    run_v1: bool = True
    run_v2: bool = True
    run_v3: bool = True
    run_v4: bool = True
    run_v5: bool = True
    run_v6: bool = True
    v2_timeout_ms: float = 200.0
    v4_timeout: float = 8.0
    v4_iterations: int = 6
    v4_batch: int = 24
    v5_samples: int = 16
    v5_mutations: int = 8
    v5_sink: Any = None
    v6_timeout: float = 180.0
    pytest_targets: tuple[str, ...] = ()
    use_worker_pool: bool = True
    schedule_hook: Any = None
    use_reposearch: bool = True
    assumed_pure: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "run_v1",
            "run_v2",
            "run_v3",
            "run_v4",
            "run_v5",
            "run_v6",
            "use_worker_pool",
            "use_reposearch",
        ):
            object.__setattr__(self, name, bool(getattr(self, name)))
        object.__setattr__(self, "pytest_targets", tuple(str(item) for item in self.pytest_targets))
        object.__setattr__(self, "assumed_pure", tuple(str(item) for item in self.assumed_pure))
        object.__setattr__(self, "v2_timeout_ms", max(1.0, float(self.v2_timeout_ms)))
        object.__setattr__(self, "v4_timeout", max(0.1, float(self.v4_timeout)))
        object.__setattr__(self, "v4_iterations", max(1, int(self.v4_iterations)))
        object.__setattr__(self, "v4_batch", max(1, int(self.v4_batch)))
        object.__setattr__(self, "v5_samples", max(1, int(self.v5_samples)))
        object.__setattr__(self, "v5_mutations", max(0, int(self.v5_mutations)))
        object.__setattr__(self, "v6_timeout", max(0.1, float(self.v6_timeout)))


@dataclass(frozen=True)
class StageResult:
    stage: str
    status: Verdict = Verdict.UNKNOWN
    obligations: tuple[Obligation, ...] = ()
    elapsed_ms: float = 0.0
    detail: str = ""
    witness_count: int = 0
    schedule: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if self.schedule is not None:
            object.__setattr__(self, "schedule", MappingProxyType(dict(self.schedule)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status.value,
            "elapsed_ms": self.elapsed_ms,
            "detail": self.detail,
            "witness_count": self.witness_count,
            "obligations": [item.as_dict() for item in self.obligations],
            "schedule": _plain(self.schedule) if self.schedule is not None else None,
            "metadata": _plain(self.metadata),
        }


@dataclass(frozen=True)
class LadderResult:
    certificate: Certificate
    delta: DeltaIR
    stages: tuple[StageResult, ...] = ()
    witnesses: tuple[Witness, ...] = ()
    elapsed_ms: float = 0.0
    spec: SpecContract | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def status(self) -> Verdict:
        return self.certificate.status

    @property
    def committable(self) -> bool:
        return can_commit(self.certificate, require_valid_digest=True)

    @property
    def stage_map(self) -> dict[str, StageResult]:
        return {stage.stage: stage for stage in self.stages}

    def require_committable(self) -> Certificate:
        if not self.committable:
            raise TrustBoundaryError(
                "verification ladder did not produce a committable certificate: "
                f"status={self.certificate.status.value}"
            )
        return self.certificate

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "committable": self.committable,
            "certificate": self.certificate.as_dict(),
            "delta": self.delta.as_dict(),
            "stages": [stage.as_dict() for stage in self.stages],
            "witnesses": [witness.as_dict() for witness in self.witnesses],
            "elapsed_ms": self.elapsed_ms,
            "metadata": _plain(self.metadata),
        }


class _ObligationTable:
    """Last-precise-wins table with terminal refutations."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], tuple[Obligation, bool]] = {}

    def __contains__(self, key: tuple[str, str]) -> bool:
        return key in self._items

    def get(self, kind: str, subject: str) -> Obligation | None:
        item = self._items.get((kind, subject))
        return item[0] if item else None

    def put(self, obligation: Obligation, *, terminal: bool = False) -> None:
        key = (obligation.kind, obligation.subject)
        existing = self._items.get(key)
        if existing is not None:
            previous, previous_terminal = existing
            if previous_terminal and not obligation.refuted:
                return
            if previous.refuted and not terminal:
                # A later precise stage may replace a syntactic false positive,
                # but a concrete witness may never be replaced.
                pass
            if previous.proved and obligation.unknown:
                return
        self._items[key] = (obligation, terminal)

    def extend(self, obligations: Iterable[Obligation], *, terminal: bool = False) -> None:
        for obligation in obligations:
            self.put(obligation, terminal=terminal)

    def for_subject(self, subject: str) -> tuple[Obligation, ...]:
        return tuple(
            obligation
            for (kind, item_subject), (obligation, _terminal) in sorted(self._items.items())
            if item_subject == subject
        )

    def for_kind(self, kind: str) -> tuple[Obligation, ...]:
        return tuple(
            obligation
            for (item_kind, _subject), (obligation, _terminal) in sorted(self._items.items())
            if item_kind == kind
        )

    def all(self) -> tuple[Obligation, ...]:
        return tuple(
            obligation
            for _key, (obligation, _terminal) in sorted(self._items.items())
        )

    @property
    def refuted(self) -> bool:
        return any(item.refuted for item in self.all())

    @property
    def unknown(self) -> bool:
        return any(item.unknown for item in self.all())

    @property
    def all_proved(self) -> bool:
        items = self.all()
        return bool(items) and all(item.proved for item in items)


def _stage_status(obligations: Iterable[Obligation]) -> Verdict:
    items = tuple(obligations)
    if any(item.refuted for item in items):
        return Verdict.REFUTED
    if items and all(item.proved for item in items):
        return Verdict.PROVED
    return Verdict.UNKNOWN


def _capture_schedule(
    hook: Any,
    stage: str,
    context: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    if hook is None:
        return None
    try:
        if hasattr(hook, "snapshot"):
            value = hook.snapshot(stage, context)
        elif callable(hook):
            try:
                value = hook(stage, context)
            except TypeError:
                value = hook(context)
        else:
            value = hook
    except Exception as exc:
        return {"read_only": True, "stage": stage, "error": f"schedule hook failed: {exc}"}
    return copy.deepcopy(_plain(value)) if isinstance(value, Mapping) else {"value": _plain(value)}


def _run_pytest(
    root: str,
    targets: Sequence[str],
    *,
    timeout: float,
    use_worker_pool: bool,
) -> dict[str, Any]:
    """Use the project's warm worker-pool runner when it is importable."""

    if use_worker_pool:
        try:
            from early_agi.operators.dark_state import run_pytest  # noqa: PLC0415

            return dict(run_pytest(root, targets, timeout=timeout, use_worker_pool=True))
        except Exception:
            pass
    command = [
        sys.executable,
        *( ["-P"] if sys.version_info >= (3, 11) else []),
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "-p",
        "no:debugging",
        *targets,
    ]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "returncode": None,
            "passed": None,
            "stdout": "",
            "stderr": str(exc),
            "verification_mode": "pytest_full",
        }
    if completed.returncode == 0:
        passed: bool | None = True
    elif completed.returncode == 1:
        passed = False
    else:
        passed = None
    return {
        "returncode": completed.returncode,
        "passed": passed,
        "stdout": (completed.stdout or "")[-4000:],
        "stderr": (completed.stderr or "")[-4000:],
        "verification_mode": "pytest_full",
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
    }


class VerificationLadder:
    """Orchestrate V0 -> V6 over a parsed delta."""

    def __init__(self, config: LadderConfig | None = None) -> None:
        self.config = config or LadderConfig()

    def verify(
        self,
        root: str,
        *,
        patch: str | None = None,
        files: Mapping[str, str] | Iterable[str] | None = None,
        before_sources: Mapping[str, str] | None = None,
        changed_paths: Iterable[str] | None = None,
        spec: SpecContract | None = None,
    ) -> LadderResult:
        delta = extract_delta(
            root,
            patch,
            files=files,
            before_sources=before_sources,
            changed_paths=changed_paths,
            use_reposearch=self.config.use_reposearch,
        )
        return self.run(delta, spec=spec)

    def run(self, delta: DeltaIR, *, spec: SpecContract | None = None) -> LadderResult:
        spec = spec or self.config.spec
        started = time.perf_counter()
        stages: list[StageResult] = []
        witnesses: list[Witness] = []
        table = _ObligationTable()

        # ---- V0 -------------------------------------------------------
        stage_start = time.perf_counter()
        schedule = _capture_schedule(
            self.config.schedule_hook,
            "V0",
            {"delta": delta.as_dict(), "spec": spec.as_dict() if hasattr(spec, "as_dict") else None},
        )
        try:
            v0 = run_v0(delta, spec)
            static = emit_obligations(delta, spec)
            if not delta.files:
                table.put(
                    Obligation(
                        kind="v0_no_changes",
                        status=Verdict.UNKNOWN,
                        subject="<delta>",
                        detail="empty delta: nothing to verify",
                        validator="V0",
                    )
                )
            if v0.findings:
                for finding in v0.findings:
                    table.put(finding.as_obligation(), terminal=True)
                stage = StageResult(
                    stage="V0",
                    status=Verdict.REFUTED,
                    obligations=tuple(finding.as_obligation() for finding in v0.findings),
                    elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                    detail=f"{len(v0.findings)} static cheat finding(s)",
                    schedule=schedule,
                    metadata={"elapsed_us": v0.elapsed_us, "within_budget": v0.within_budget},
                )
                stages.append(stage)
                return self._finish(delta, table, stages, witnesses, started, spec, v6=False)
            # Static V0 obligations are precise enough to seed the table, but
            # V1 may refine syntactic false positives.
            table.extend(static, terminal=False)
            stages.append(
                StageResult(
                    stage="V0",
                    status=_stage_status(static),
                    obligations=static,
                    elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                    detail=f"{len(static)} static obligations emitted",
                    schedule=schedule,
                    metadata={"elapsed_us": v0.elapsed_us, "within_budget": v0.within_budget},
                )
            )
        except Exception as exc:
            stages.append(
                StageResult(
                    stage="V0",
                    status=Verdict.UNKNOWN,
                    elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                    detail=f"V0 failed: {exc}",
                    schedule=schedule,
                )
            )
            return self._finish(delta, table, stages, witnesses, started, spec, v6=False)

        # ---- V1 -------------------------------------------------------
        stage_start = time.perf_counter()
        schedule = _capture_schedule(self.config.schedule_hook, "V1", {"delta_digest": _digest(delta.as_dict())})
        v1_results: list[WPResult] = []
        v1_obligations: list[Obligation] = []
        if self.config.run_v1:
            analyzer = AbstractWP(
                allowed_effects=spec.allowed_effects if spec else None,
                forbidden_effects=(spec.forbidden_effects if spec else FORBIDDEN_EFFECTS) | FORBIDDEN_EFFECTS,
            )
            for changed_file in delta.files:
                for function in changed_file.functions:
                    if not function.after_source or function.qualname == "<module>":
                        continue
                    try:
                        result = analyzer.analyze(
                            function.after_source,
                            module_source=changed_file.after_source,
                            qualname=f"{function.path}:{function.qualname}",
                        )
                    except Exception:
                        continue
                    v1_results.append(result)
                    for obligation in result.obligations:
                        v1_obligations.append(
                            obligation.with_status(
                                obligation.status,
                                validator="V1",
                                detail=obligation.detail,
                            )
                        )
            table.extend(v1_obligations, terminal=False)
        stages.append(
            StageResult(
                stage="V1",
                status=_stage_status(v1_obligations) if self.config.run_v1 else Verdict.UNKNOWN,
                obligations=tuple(v1_obligations),
                elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                detail="abstract weakest-precondition pass" if self.config.run_v1 else "disabled",
                schedule=schedule,
                metadata={"functions": len(v1_results)},
            )
        )

        # ---- V2 -------------------------------------------------------
        stage_start = time.perf_counter()
        schedule = _capture_schedule(self.config.schedule_hook, "V2", {"budget_ms": self.config.v2_timeout_ms})
        v2_obligations: list[Obligation] = []
        v2_result: SMTResult | None = None
        if self.config.run_v2:
            verifier = SMTVerifier(timeout_ms=self.config.v2_timeout_ms)
            for changed_file in delta.files:
                for function in changed_file.functions:
                    if not function.after_source or function.qualname == "<module>":
                        continue
                    subject = f"{function.path}:{function.qualname}"
                    pending = tuple(
                        item
                        for item in table.for_subject(subject)
                        if item.kind in {"none_deref", "div_by_zero", "index_bounds"} and item.unknown
                    )
                    if not pending:
                        continue
                    try:
                        result = verifier.refine(function, pending, source=function.after_source)
                    except Exception:
                        continue
                    v2_result = result
                    for obligation in result.obligations:
                        v2_obligations.append(
                            obligation.with_status(obligation.status, validator="V2")
                            if obligation.status is not Verdict.UNKNOWN or result.available
                            else obligation
                        )
            table.extend(v2_obligations, terminal=False)
        stages.append(
            StageResult(
                stage="V2",
                status=_stage_status(v2_obligations) if self.config.run_v2 else Verdict.UNKNOWN,
                obligations=tuple(v2_obligations),
                elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                detail=(
                    f"Z3 residuals ({'available' if v2_result and v2_result.available else 'unavailable'})"
                    if self.config.run_v2
                    else "disabled"
                ),
                schedule=schedule,
                metadata={
                    "available": bool(v2_result and v2_result.available),
                    "timed_out": bool(v2_result and v2_result.timed_out),
                },
            )
        )

        if table.refuted:
            return self._finish(delta, table, stages, witnesses, started, spec, v6=False)

        # ---- V3 -------------------------------------------------------
        stage_start = time.perf_counter()
        schedule = _capture_schedule(self.config.schedule_hook, "V3", {"stage": "footprint"})
        v3_obligations: list[Obligation] = []
        v3_results: list[FootprintResult] = []
        if self.config.run_v3:
            analyzer = FootprintAnalyzer(assume_pure=self.config.assumed_pure)
            for changed_file in delta.files:
                for function in changed_file.functions:
                    if not function.after_source or function.qualname == "<module>":
                        continue
                    subject = f"{function.path}:{function.qualname}"
                    before_footprint: Footprint | None = None
                    if function.before_source:
                        try:
                            before_footprint = analyzer.footprint(
                                function,
                                source=function.before_source,
                                module_source=changed_file.before_source,
                            )
                        except Exception:
                            before_footprint = None
                    required = spec.params_for(function.path, function.qualname) if spec else ()
                    try:
                        result = analyzer.check(
                            function,
                            source=function.after_source,
                            module_source=changed_file.after_source,
                            spec=spec,
                            required_params=required,
                            before=before_footprint,
                            subject=subject,
                        )
                    except Exception:
                        continue
                    v3_results.append(result)
                    for obligation in result.obligations:
                        v3_obligations.append(
                            obligation.with_status(obligation.status, validator="V3")
                        )
            table.extend(v3_obligations, terminal=False)
        stages.append(
            StageResult(
                stage="V3",
                status=_stage_status(v3_obligations) if self.config.run_v3 else Verdict.UNKNOWN,
                obligations=tuple(v3_obligations),
                elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                detail="effect/read/write footprint pass" if self.config.run_v3 else "disabled",
                schedule=schedule,
                metadata={"functions": len(v3_results)},
            )
        )

        if table.refuted:
            return self._finish(delta, table, stages, witnesses, started, spec, v6=False)

        # ---- V4 -------------------------------------------------------
        stage_start = time.perf_counter()
        schedule = _capture_schedule(self.config.schedule_hook, "V4", {"iterations": self.config.v4_iterations})
        v4_obligations: list[Obligation] = []
        v4_results: list[V4Result] = []
        if self.config.run_v4:
            verifier = WitnessVerifier(
                timeout=self.config.v4_timeout,
                iterations=self.config.v4_iterations,
                batch=self.config.v4_batch,
            )
            for changed_file in delta.files:
                for function in changed_file.functions:
                    if not function.after_source or not function.before_source or function.qualname == "<module>":
                        continue
                    subject = f"{function.path}:{function.qualname}"
                    pending = tuple(
                        item for item in table.for_subject(subject) if item.unknown and item.kind in _V4_KINDS
                    )
                    if not pending:
                        continue
                    try:
                        result = verifier.check(
                            function,
                            pending,
                            source=function.after_source,
                            module_source=changed_file.after_source,
                            before_source=function.before_source,
                            subject=subject,
                        )
                    except Exception:
                        continue
                    v4_results.append(result)
                    witnesses.extend(result.witnesses)
                    v4_obligations.extend(result.obligations)
            table.extend(v4_obligations, terminal=any(item.refuted for item in v4_obligations))
        stages.append(
            StageResult(
                stage="V4",
                status=_stage_status(v4_obligations) if self.config.run_v4 else Verdict.UNKNOWN,
                obligations=tuple(v4_obligations),
                elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                detail=(
                    f"{sum(len(item.witnesses) for item in v4_results)} witness(es)"
                    if self.config.run_v4
                    else "disabled"
                ),
                witness_count=sum(len(item.witnesses) for item in v4_results),
                schedule=schedule,
                metadata={"functions": len(v4_results)},
            )
        )

        if table.refuted:
            return self._finish(delta, table, stages, witnesses, started, spec, v6=False)

        # ---- V5 -------------------------------------------------------
        stage_start = time.perf_counter()
        schedule = _capture_schedule(self.config.schedule_hook, "V5", {"samples": self.config.v5_samples})
        v5_obligations: list[Obligation] = []
        v5_results: list[V5Result] = []
        if self.config.run_v5:
            verifier = BehavioralVerifier(
                sink=self.config.v5_sink,
                samples=self.config.v5_samples,
                mutations=self.config.v5_mutations,
                timeout=self.config.v4_timeout,
            )
            for changed_file in delta.files:
                for function in changed_file.functions:
                    if not function.after_source or not function.before_source or function.qualname == "<module>":
                        continue
                    subject = f"{function.path}:{function.qualname}"
                    pending = tuple(item for item in table.for_subject(subject) if item.unknown)
                    try:
                        result = verifier.check(
                            function,
                            pending,
                            source=function.after_source,
                            module_source=changed_file.after_source,
                            before_source=function.before_source,
                            subject=subject,
                        )
                    except Exception:
                        continue
                    v5_results.append(result)
                    v5_obligations.extend(result.obligations)
            table.extend(v5_obligations, terminal=any(item.refuted for item in v5_obligations))
        stages.append(
            StageResult(
                stage="V5",
                status=_stage_status(v5_obligations) if self.config.run_v5 else Verdict.UNKNOWN,
                obligations=tuple(v5_obligations),
                elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                detail=(
                    "behavioral diff + mutation sensitivity"
                    if self.config.run_v5
                    else "disabled"
                ),
                schedule=schedule,
                metadata={
                    "functions": len(v5_results),
                    "sensitivity": (
                        sum(item.sensitivity for item in v5_results) / len(v5_results)
                        if v5_results
                        else 0.0
                    ),
                },
            )
        )

        if table.refuted:
            return self._finish(delta, table, stages, witnesses, started, spec, v6=False)

        # ---- V6 -------------------------------------------------------
        stage_start = time.perf_counter()
        schedule = _capture_schedule(self.config.schedule_hook, "V6", {"targets": list(self.config.pytest_targets)})
        v6_passed = False
        v6_obligation: Obligation | None = None
        v6_metadata: dict[str, Any] = {}
        if self.config.run_v6:
            result = _run_pytest(
                delta.root,
                self.config.pytest_targets,
                timeout=self.config.v6_timeout,
                use_worker_pool=self.config.use_worker_pool,
            )
            v6_metadata = {
                "returncode": result.get("returncode"),
                "verification_mode": result.get("verification_mode"),
                "elapsed_ms": result.get("elapsed_ms"),
            }
            if result.get("passed") is True:
                v6_passed = True
                witness = Witness(
                    kind="pytest_full",
                    payload={
                        "verification_mode": "pytest_full",
                        "returncode": 0,
                        "targets": list(self.config.pytest_targets),
                        "stdout_tail": str(result.get("stdout", ""))[-1000:],
                    },
                    validator="V6",
                    passed=True,
                )
                witnesses.append(witness)
                v6_obligation = Obligation(
                    kind="v6_pytest_full",
                    status=Verdict.PROVED,
                    subject="pytest",
                    detail="warm pytest_full passed",
                    validator="V6",
                )
            elif result.get("passed") is False:
                v6_obligation = Obligation(
                    kind="v6_pytest_failure",
                    status=Verdict.REFUTED,
                    subject="pytest",
                    detail="pytest_full failed",
                    validator="V6",
                )
            else:
                v6_obligation = Obligation(
                    kind="v6_pytest_full",
                    status=Verdict.UNKNOWN,
                    subject="pytest",
                    detail=f"pytest_full unavailable: {result.get('stderr', '')[:200]}",
                    validator="V6",
                )
            table.put(v6_obligation, terminal=v6_obligation.refuted)
        stages.append(
            StageResult(
                stage="V6",
                status=(
                    v6_obligation.status
                    if v6_obligation is not None
                    else Verdict.UNKNOWN
                ),
                obligations=(v6_obligation,) if v6_obligation else (),
                elapsed_ms=(time.perf_counter() - stage_start) * 1000.0,
                detail=(
                    "pytest_full passed"
                    if v6_passed
                    else "pytest_full failed"
                    if v6_obligation is not None and v6_obligation.refuted
                    else "pytest_full unavailable"
                    if self.config.run_v6
                    else "disabled"
                ),
                witness_count=1 if v6_passed else 0,
                schedule=schedule,
                metadata=v6_metadata,
            )
        )
        return self._finish(delta, table, stages, witnesses, started, spec, v6=v6_passed)

    # ------------------------------------------------------------------
    def _finish(
        self,
        delta: DeltaIR,
        table: _ObligationTable,
        stages: list[StageResult],
        witnesses: list[Witness],
        started: float,
        spec: SpecContract | None,
        *,
        v6: bool,
    ) -> LadderResult:
        obligations = table.all()
        if any(item.refuted for item in obligations):
            status = Verdict.REFUTED
        elif v6 or table.all_proved:
            status = Verdict.PROVED
        else:
            status = Verdict.UNKNOWN
        metadata = {
            "root": delta.root,
            "delta_digest": _digest(delta.as_dict()),
            "stages": {stage.stage: stage.as_dict() for stage in stages},
            "v6_attested": v6,
            "obligations": len(obligations),
            "spec": _plain(spec.as_dict()) if spec is not None else None,
            "schedule_read_only": self.config.schedule_hook is not None,
        }
        certificate = Certificate(
            status=status,
            obligations=obligations,
            witnesses=tuple(witnesses),
            metadata=metadata,
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        return LadderResult(
            certificate=certificate,
            delta=delta,
            stages=tuple(stages),
            witnesses=tuple(witnesses),
            elapsed_ms=elapsed,
            spec=spec,
            metadata={
                "v6_attested": v6,
                "stage_count": len(stages),
                "obligations": len(obligations),
            },
        )


def verify(
    root: str,
    *,
    patch: str | None = None,
    files: Mapping[str, str] | Iterable[str] | None = None,
    before_sources: Mapping[str, str] | None = None,
    changed_paths: Iterable[str] | None = None,
    spec: SpecContract | None = None,
    config: LadderConfig | None = None,
) -> LadderResult:
    return VerificationLadder(config).verify(
        root,
        patch=patch,
        files=files,
        before_sources=before_sources,
        changed_paths=changed_paths,
        spec=spec,
    )
