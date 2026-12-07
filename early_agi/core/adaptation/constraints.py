"""Compact failure-to-constraint distillation for gate results and CEGIS."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "CegisCounterexample",
    "CegisSession",
    "ContractContradiction",
    "counterexamples_from_failure",
    "distilled_constraint",
]


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), default=str)


def _model_text(model: Any) -> str:
    if isinstance(model, Mapping):
        return ", ".join(f"{key} == {value!r}" for key, value in sorted(model.items()))
    return str(model)


def distilled_constraint(name: str, result: Mapping[str, Any]) -> str | None:
    """Turn a binary gate failure into one minimal, actionable assertion.

    Only the failing assertion or SMT counterexample is retained. Raw stack
    traces and tool diagnostics stay out of prompt/state history.
    """
    if result.get("passed") is not False and result.get("verdict") != "fail":
        return None
    constraint = str(result.get("constraint") or "").strip()
    if constraint:
        return constraint
    assertion = str(result.get("assertion") or "").strip()
    if assertion:
        return assertion if assertion.startswith("assert ") else f"assert {assertion}"
    model = result.get("model") or result.get("counterexample")
    if model:
        rendered = _model_text(model)
        return f"counterexample: {rendered[:240]}"
    failures = result.get("failures")
    if isinstance(failures, Sequence) and not isinstance(failures, (str, bytes)) and failures:
        first = failures[0]
        if isinstance(first, Mapping):
            assertion = str(first.get("assertion") or first.get("message") or "").strip()
            if assertion:
                return assertion if assertion.startswith("assert ") else f"assert {assertion}"
    return f"assert not {name}_failed"


@dataclass(frozen=True)
class CegisCounterexample:
    """One minimal, deduplicable concrete failure used as a hard repair input."""

    stage: str
    constraint: str
    kind: str = "failure"
    model: Mapping[str, Any] = field(default_factory=dict)
    trace: tuple[str, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        if len(self.constraint) > 800:
            object.__setattr__(self, "constraint", self.constraint[:800])
        object.__setattr__(self, "stage", str(self.stage).upper())
        object.__setattr__(self, "model", _freeze(dict(self.model)))
        object.__setattr__(self, "trace", tuple(str(item)[:500] for item in self.trace))

    @property
    def digest(self) -> str:
        return hashlib.sha256(_canonical(self.as_dict()).encode("utf-8")).hexdigest()

    @property
    def is_sat_model(self) -> bool:
        return self.kind == "sat_model"

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "kind": self.kind,
            "constraint": self.constraint,
            "model": _plain(self.model),
            "trace": list(self.trace),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ContractContradiction:
    """An UNSAT core for contradictory assume/guarantee boundary contracts.

    This is deliberately not a CEGIS counterexample: it explains an impossible
    contract, while a SAT model is a concrete input that falsifies a candidate.
    """

    core: tuple[str, ...]
    detail: str = "contradictory boundary assume/guarantee contracts"

    def as_dict(self) -> dict[str, Any]:
        return {"kind": "unsat_core", "core": list(self.core), "detail": self.detail}


def _from_z3(payload: Any) -> CegisCounterexample | None:
    model = getattr(payload, "model", None)
    verdict = getattr(payload, "verdict", None)
    if model is None and isinstance(payload, Mapping):
        model = payload.get("model")
        verdict = payload.get("verdict", payload.get("status"))
    verdict_text = str(getattr(verdict, "value", verdict)).upper()
    if not model or verdict_text not in {"REFUTED", "SAT", "SATISFIABLE"}:
        return None
    kind = (
        getattr(payload, "kind", "obligation")
        if not isinstance(payload, Mapping)
        else payload.get("kind", "obligation")
    )
    expression = (
        getattr(payload, "expression", "")
        if not isinstance(payload, Mapping)
        else payload.get("expression", "")
    )
    if isinstance(model, Mapping):
        binding = dict(model)
        rendered = _model_text(binding)
    else:
        binding = {"model": str(model)}
        rendered = str(model)
    return CegisCounterexample(
        stage="V2",
        kind="sat_model",
        constraint=f"counterexample: {rendered}"[:800],
        model=binding,
        detail=f"Z3 SAT model disproves {kind}: {expression}"[:500],
    )


def _from_witness(payload: Any) -> CegisCounterexample | None:
    data = getattr(payload, "payload", payload)
    if not isinstance(data, Mapping):
        return None
    observed = data.get("observed", {})
    args = data.get("args", data.get("input", ()))
    exception = observed.get("exception") if isinstance(observed, Mapping) else None
    trace = data.get("trace", ())
    if isinstance(trace, str):
        trace = (trace,)
    if not args and not exception and not trace:
        return None
    rendered = f"args={_canonical(args)}"
    if exception:
        rendered += f" -> {exception}"
    return CegisCounterexample(
        stage="V4",
        kind="witness_trace",
        constraint=f"counterexample: {rendered}"[:800],
        model={"args": _plain(args), "exception": exception or ""},
        trace=tuple(str(item) for item in trace),
        detail="subprocess witness replay",
    )


def counterexamples_from_failure(failure: Any) -> tuple[CegisCounterexample, ...]:
    """Normalize V0/V1/V2/V4/V5/pytest failures without mixing UNSAT cores."""

    if isinstance(failure, Sequence) and not isinstance(failure, (str, bytes, Mapping)):
        return tuple(example for item in failure for example in counterexamples_from_failure(item))
    z3 = _from_z3(failure)
    if z3 is not None:
        return (z3,)
    witness = _from_witness(failure)
    if witness is not None:
        return (witness,)
    if isinstance(failure, CegisCounterexample):
        return (failure,)
    if not isinstance(failure, Mapping):
        text = str(failure)
        return (CegisCounterexample("PYTEST", f"assert not failure: {text[:240]}", detail=text[:500]),)
    if "unsat_core" in failure or failure.get("kind") == "unsat_core":
        return ()
    stage = str(failure.get("stage", failure.get("validator", "PYTEST"))).upper()
    if stage == "V2":
        return ()
    name = str(failure.get("name", failure.get("kind", stage.lower())))
    constraint = distilled_constraint(name, {**failure, "passed": False, "verdict": "fail"})
    if constraint is None:
        return ()
    model = failure.get("model") if isinstance(failure.get("model"), Mapping) else {}
    trace = failure.get("trace", ())
    if isinstance(trace, str):
        trace = (trace,)
    return (
        CegisCounterexample(
            stage=stage,
            kind=str(failure.get("kind", "failure")),
            constraint=constraint,
            model=model,
            trace=tuple(str(item) for item in trace),
            detail=str(failure.get("detail", failure.get("message", "")))[:500],
        ),
    )


@dataclass
class CegisSession:
    """Bounded CEGIS state: at most three rounds and no repeated examples."""

    max_rounds: int = 3
    seen: set[str] = field(default_factory=set)
    rounds: int = 0
    constraints: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.max_rounds = max(1, min(3, int(self.max_rounds)))

    @property
    def exhausted(self) -> bool:
        return self.rounds >= self.max_rounds

    def register(self, examples: Iterable[CegisCounterexample]) -> tuple[CegisCounterexample, ...]:
        if self.exhausted:
            return ()
        examples = tuple(examples)
        if any(example.digest in self.seen for example in examples):
            return ()
        unique = sorted(
            {example.digest: example for example in examples}.values(),
            key=lambda item: (len(item.constraint), item.stage, item.digest),
        )
        if not unique:
            return ()
        self.rounds += 1
        for example in unique:
            self.seen.add(example.digest)
            if example.constraint not in self.constraints:
                self.constraints.append(example.constraint)
        # Hard prompts stay bounded even for verbose witness traces.
        self.constraints = self.constraints[-8:]
        return unique
