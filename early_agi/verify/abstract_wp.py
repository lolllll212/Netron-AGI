"""V1 abstract weakest-precondition reference and the optional native bridge.

The Python implementation is the normative reference: outward-rounded intervals,
definite/possible nullness, read/write/effect footprint, and taint propagate
through a small Python abstract interpreter.  If the native extension exposes
``wp_interval_arith`` (a PyO3 wrapper over ``netron_wp.c``), float interval
operations can use the C99 kernel without changing the public result shape.
"""

from __future__ import annotations

import ast
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntFlag
from types import MappingProxyType
from typing import Any

from .certificate import Obligation, ObligationKind, Verdict
from .obligations import FORBIDDEN_EFFECTS, classify_effects

__all__ = [
    "AbstractState",
    "AbstractValue",
    "AbstractWP",
    "Interval",
    "NativeWPBridge",
    "Nullness",
    "WPResult",
    "analyze_function",
    "native_available",
    "wp_interval",
]

_BOTTOM = object()


def _round_down(value: float) -> float:
    return math.nextafter(value, -math.inf) if math.isfinite(value) else value


def _round_up(value: float) -> float:
    return math.nextafter(value, math.inf) if math.isfinite(value) else value


def _interval_bounds(lo: int | float, hi: int | float, kind: str) -> Interval:
    if (isinstance(lo, float) and math.isnan(lo)) or (isinstance(hi, float) and math.isnan(hi)):
        return Interval.top(kind)
    return Interval(lo=lo, hi=hi, kind=kind)


@dataclass(frozen=True)
class Interval:
    """Outward-rounded interval with an explicit bottom/top representation."""

    lo: float | int = -math.inf
    hi: float | int = math.inf
    kind: str = "float"
    bottom: bool = False

    def __post_init__(self) -> None:
        if self.kind not in {"int", "float"}:
            raise ValueError("interval kind must be int or float")
        if not self.bottom and self.lo > self.hi:
            object.__setattr__(self, "bottom", True)

    @classmethod
    def empty(cls, kind: str = "float") -> Interval:
        return cls(bottom=True, kind=kind)

    @classmethod
    def top(cls, kind: str = "float") -> Interval:
        return cls(lo=-math.inf, hi=math.inf, kind=kind)

    @classmethod
    def constant(cls, value: int | float | bool) -> Interval:
        if isinstance(value, bool):
            return cls(lo=int(value), hi=int(value), kind="int")
        if isinstance(value, int):
            return cls(lo=value, hi=value, kind="int")
        return cls(lo=value, hi=value, kind="float")

    @classmethod
    def of(cls, lo: int | float, hi: int | float, kind: str | None = None) -> Interval:
        selected = kind or ("int" if isinstance(lo, int) and isinstance(hi, int) else "float")
        return cls(lo=lo, hi=hi, kind=selected)

    @property
    def is_bottom(self) -> bool:
        return self.bottom

    @property
    def is_top(self) -> bool:
        return not self.bottom and self.lo == -math.inf and self.hi == math.inf

    @property
    def width(self) -> float:
        if self.bottom:
            return 0.0
        return float(self.hi) - float(self.lo)

    @property
    def lower(self) -> float:
        return math.inf if self.bottom else float(self.lo)

    @property
    def upper(self) -> float:
        return -math.inf if self.bottom else float(self.hi)

    @property
    def contains_zero(self) -> bool:
        return not self.bottom and self.lo <= 0 <= self.hi

    def contains(self, value: int | float) -> bool:
        return not self.bottom and self.lo <= value <= self.hi

    def __contains__(self, value: object) -> bool:
        return isinstance(value, (int, float)) and self.contains(value)

    def join(self, other: Interval) -> Interval:
        if self.bottom:
            return other
        if other.bottom:
            return self
        kind = "float" if "float" in {self.kind, other.kind} else "int"
        return Interval(lo=min(self.lo, other.lo), hi=max(self.hi, other.hi), kind=kind)

    def intersect(self, other: Interval) -> Interval:
        if self.bottom or other.bottom:
            return Interval.empty(self.kind)
        kind = "float" if "float" in {self.kind, other.kind} else "int"
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        if lo > hi:
            return Interval.empty(kind)
        return Interval(lo=lo, hi=hi, kind=kind)

    def widen(self, other: Interval) -> Interval:
        joined = self.join(other)
        if joined.bottom:
            return joined
        lo = -math.inf if joined.lo < self.lo else joined.lo
        hi = math.inf if joined.hi > self.hi else joined.hi
        return Interval(lo=lo, hi=hi, kind=joined.kind)

    def add(self, other: Interval) -> Interval:
        if self.bottom or other.bottom:
            return Interval.empty("float")
        if self.kind == other.kind == "int":
            return _interval_bounds(self.lo + other.lo, self.hi + other.hi, "int")
        return _interval_bounds(
            _round_down(float(self.lo) + float(other.lo)),
            _round_up(float(self.hi) + float(other.hi)),
            "float",
        )

    def sub(self, other: Interval) -> Interval:
        return self.add(other.neg())

    def neg(self) -> Interval:
        if self.bottom:
            return self
        return Interval(lo=-self.hi, hi=-self.lo, kind=self.kind)

    def mul(self, other: Interval) -> Interval:
        if self.bottom or other.bottom:
            return Interval.empty("float")
        if self.kind == other.kind == "int":
            products = [
                self.lo * other.lo,
                self.lo * other.hi,
                self.hi * other.lo,
                self.hi * other.hi,
            ]
            if any(isinstance(value, float) and math.isnan(value) for value in products):
                return Interval.top("int")
            return Interval.of(min(products), max(products), "int")
        products = [
            float(self.lo) * float(other.lo),
            float(self.lo) * float(other.hi),
            float(self.hi) * float(other.lo),
            float(self.hi) * float(other.hi),
        ]
        if any(math.isnan(value) for value in products):
            return Interval.top("float")
        return _interval_bounds(_round_down(min(products)), _round_up(max(products)), "float")

    def div(self, other: Interval) -> Interval:
        if self.bottom or other.bottom:
            return Interval.empty("float")
        if other.contains_zero:
            return Interval.top("float")
        values = [
            float(self.lo) / float(other.lo),
            float(self.lo) / float(other.hi),
            float(self.hi) / float(other.lo),
            float(self.hi) / float(other.hi),
        ]
        if any(math.isnan(value) for value in values):
            return Interval.top("float")
        return _interval_bounds(_round_down(min(values)), _round_up(max(values)), "float")

    def floordiv(self, other: Interval) -> Interval:
        quotient = self.div(other)
        if quotient.bottom or quotient.is_top:
            return quotient
        lo = quotient.lo if not math.isfinite(quotient.lo) else math.floor(quotient.lo)
        hi = quotient.hi if not math.isfinite(quotient.hi) else math.floor(quotient.hi)
        return _interval_bounds(lo, hi, "int")

    def mod(self, other: Interval) -> Interval:
        if other.contains_zero:
            return Interval.top("int" if self.kind == other.kind == "int" else "float")
        if self.kind == other.kind == "int" and other.lo == other.hi:
            modulus = int(other.lo)
            return Interval.of(-abs(modulus) + 1, abs(modulus) - 1, "int")
        return Interval.top("float")

    def nonzero_part(self) -> Interval:
        """Refine to the part of the interval excluding zero."""

        if self.bottom or not self.contains_zero:
            return self
        lower = 0 if self.lo < 0 else _round_up(0.0)
        upper = 0 if self.hi > 0 else _round_down(0.0)
        if self.lo < 0 <= self.hi:
            lower = self.lo
            upper = _round_down(0.0)
            return Interval(lo=lower, hi=upper, kind=self.kind)
        return Interval(lo=_round_up(0.0), hi=self.hi, kind=self.kind)

    def zero_part(self) -> Interval:
        if self.contains_zero:
            return Interval.constant(0)
        return Interval.empty(self.kind)

    def as_tuple(self) -> tuple[float, float, bool]:
        return (self.lower, self.upper, self.bottom)


class Nullness(IntFlag):
    BOTTOM = 0
    NULL = 1
    NONNULL = 2
    BOTH = 3


class NativeWPBridge:
    """Thin optional bridge to the PyO3 wrapper over ``netron_wp.c``."""

    def __init__(self, module: Any | None = None) -> None:
        self._module = module
        if module is None:
            try:
                import netron_native as native  # type: ignore import-not-found
            except (ImportError, OSError):
                native = None
            self._module = native

    @property
    def available(self) -> bool:
        return self._module is not None and hasattr(self._module, "wp_interval_arith")

    def arith(self, op: str, left: Interval, right: Interval) -> Interval | None:
        if not self.available or left.bottom or right.bottom:
            return None
        if left.kind != "float" or right.kind != "float":
            return None
        try:
            lo, hi, bottom = self._module.wp_interval_arith(
                op,
                float(left.lo),
                float(left.hi),
                float(right.lo),
                float(right.hi),
            )
        except Exception:
            return None
        return Interval(lo=float(lo), hi=float(hi), kind="float", bottom=bool(bottom))


_NATIVE = NativeWPBridge()


def native_available() -> bool:
    return _NATIVE.available


def wp_interval(op: str, left: Interval, right: Interval) -> Interval:
    native = _NATIVE.arith(op, left, right)
    if native is not None:
        return native
    if op == "add":
        return left.add(right)
    if op == "sub":
        return left.sub(right)
    if op == "mul":
        return left.mul(right)
    if op == "div":
        return left.div(right)
    raise ValueError(f"unsupported interval op {op!r}")


@dataclass(frozen=True)
class AbstractValue:
    interval: Interval = field(default_factory=lambda: Interval.top("float"))
    nullness: Nullness = Nullness.NONNULL
    kind: str = "unknown"
    effects: frozenset[str] = frozenset()
    taint: frozenset[str] = frozenset()
    elements: tuple[AbstractValue, ...] = ()
    sequence_length: int | None = None

    @classmethod
    def top(
        cls, kind: str = "unknown", *, nullable: bool = False, taint: Iterable[str] = ()
    ) -> AbstractValue:
        return cls(
            interval=Interval.top("int" if kind == "int" else "float"),
            nullness=Nullness.BOTH if nullable else Nullness.NONNULL,
            kind=kind,
            taint=frozenset(taint),
        )

    @classmethod
    def constant(cls, value: Any, *, taint: Iterable[str] = ()) -> AbstractValue:
        if value is None:
            return cls(
                interval=Interval.empty("float"), nullness=Nullness.NULL, kind="none", taint=frozenset(taint)
            )
        if isinstance(value, bool):
            return cls(interval=Interval.constant(value), kind="bool", taint=frozenset(taint))
        if isinstance(value, int):
            return cls(interval=Interval.constant(value), kind="int", taint=frozenset(taint))
        if isinstance(value, float):
            return cls(interval=Interval.constant(value), kind="float", taint=frozenset(taint))
        if isinstance(value, str):
            return cls(
                interval=Interval.empty("float"),
                kind="str",
                sequence_length=len(value),
                taint=frozenset(taint),
            )
        return cls.top("unknown", taint=taint)

    @classmethod
    def sequence(cls, elements: Sequence[AbstractValue], *, kind: str = "sequence") -> AbstractValue:
        effects: set[str] = set()
        taint: set[str] = set()
        for element in elements:
            effects.update(element.effects)
            taint.update(element.taint)
        return cls(
            interval=Interval.empty("float"),
            kind=kind,
            effects=frozenset(effects),
            taint=frozenset(taint),
            elements=tuple(elements),
            sequence_length=len(elements),
        )

    @property
    def is_bottom(self) -> bool:
        return self.interval.bottom or self.nullness is Nullness.BOTTOM

    @property
    def length(self) -> int | None:
        return self.sequence_length

    def join(self, other: AbstractValue) -> AbstractValue:
        if self.is_bottom:
            return other
        if other.is_bottom:
            return self
        kind = self.kind if self.kind == other.kind else "unknown"
        length = self.sequence_length if self.sequence_length == other.sequence_length else None
        elements: tuple[AbstractValue, ...] = ()
        if self.elements and self.elements == other.elements:
            elements = self.elements
        return AbstractValue(
            interval=self.interval.join(other.interval),
            nullness=self.nullness | other.nullness,
            kind=kind,
            effects=self.effects | other.effects,
            taint=self.taint | other.taint,
            elements=elements,
            sequence_length=length,
        )

    def with_effects(self, effects: Iterable[str]) -> AbstractValue:
        return AbstractValue(
            interval=self.interval,
            nullness=self.nullness,
            kind=self.kind,
            effects=self.effects | frozenset(effects),
            taint=self.taint,
            elements=self.elements,
            sequence_length=self.sequence_length,
        )

    def with_taint(self, taint: Iterable[str]) -> AbstractValue:
        return AbstractValue(
            interval=self.interval,
            nullness=self.nullness,
            kind=self.kind,
            effects=self.effects,
            taint=self.taint | frozenset(taint),
            elements=self.elements,
            sequence_length=self.sequence_length,
        )

    def nonnull(self) -> AbstractValue:
        return AbstractValue(
            interval=self.interval,
            nullness=self.nullness & ~Nullness.NULL,
            kind=self.kind if self.kind != "none" else "unknown",
            effects=self.effects,
            taint=self.taint,
            elements=self.elements,
            sequence_length=self.sequence_length,
        )

    def nullable(self) -> AbstractValue:
        return AbstractValue(
            interval=self.interval,
            nullness=self.nullness | Nullness.NULL,
            kind=self.kind,
            effects=self.effects,
            taint=self.taint,
            elements=self.elements,
            sequence_length=self.sequence_length,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "interval": {
                "lo": self.interval.lower,
                "hi": self.interval.upper,
                "bottom": self.interval.bottom,
            },
            "nullness": int(self.nullness),
            "kind": self.kind,
            "effects": sorted(self.effects),
            "taint": sorted(self.taint),
            "sequence_length": self.sequence_length,
        }


@dataclass(frozen=True)
class AbstractState:
    bindings: Mapping[str, AbstractValue] = field(default_factory=dict)
    effects: frozenset[str] = frozenset()
    taint: frozenset[str] = frozenset()
    path: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", MappingProxyType(dict(self.bindings)))
        object.__setattr__(self, "effects", frozenset(self.effects))
        object.__setattr__(self, "taint", frozenset(self.taint))
        object.__setattr__(self, "path", tuple(self.path))

    def get(self, name: str) -> AbstractValue:
        return self.bindings.get(name, AbstractValue.top("unknown"))

    def set(self, name: str, value: AbstractValue) -> AbstractState:
        bindings = dict(self.bindings)
        bindings[name] = value
        return AbstractState(
            bindings=bindings,
            effects=self.effects | value.effects,
            taint=self.taint | value.taint,
            path=self.path,
        )

    def with_path(self, condition: str) -> AbstractState:
        return AbstractState(
            bindings=self.bindings, effects=self.effects, taint=self.taint, path=(*self.path, condition)
        )

    def join(self, other: AbstractState) -> AbstractState:
        names = set(self.bindings) | set(other.bindings)
        bindings = {name: self.get(name).join(other.get(name)) for name in names}
        return AbstractState(
            bindings=bindings,
            effects=self.effects | other.effects,
            taint=self.taint | other.taint,
            path=tuple(sorted(set(self.path) & set(other.path))),
        )


@dataclass(frozen=True)
class WPResult:
    function: str = ""
    obligations: tuple[Obligation, ...] = ()
    preconditions: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    return_values: tuple[AbstractValue, ...] = ()
    elapsed_ms: float = 0.0
    loops_seen: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "preconditions", MappingProxyType(dict(self.preconditions)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def status(self, kind: str) -> Verdict:
        for obligation in self.obligations:
            if obligation.kind == kind:
                return obligation.status
        return Verdict.UNKNOWN

    @property
    def proved(self) -> bool:
        return bool(self.obligations) and all(item.status is Verdict.PROVED for item in self.obligations)

    def as_dict(self) -> dict[str, Any]:
        return {
            "function": self.function,
            "obligations": [item.as_dict() for item in self.obligations],
            "preconditions": {key: list(value) for key, value in self.preconditions.items()},
            "elapsed_ms": self.elapsed_ms,
            "loops_seen": self.loops_seen,
            "metadata": dict(self.metadata),
        }


def _annotation_kind(annotation: ast.AST | None) -> tuple[str, bool]:
    if annotation is None:
        return "int", False
    text = ast.unparse(annotation)
    nullable = "None" in text
    if "bool" in text:
        return "bool", nullable
    if "float" in text or "complex" in text:
        return "float", nullable
    if "str" in text:
        return "str", nullable
    if "list" in text or "Sequence" in text or "tuple" in text:
        return "sequence", nullable
    return "int", nullable


def _issue_rank(status: Verdict) -> int:
    return {Verdict.PROVED: 0, Verdict.UNKNOWN: 1, Verdict.REFUTED: 2}[status]


class _Interpreter:
    def __init__(
        self,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        source: str,
        *,
        allowed_effects: Iterable[str] | None = None,
        forbidden_effects: Iterable[str] = FORBIDDEN_EFFECTS,
        taint_sources: Iterable[str] = (),
    ) -> None:
        self.function = function
        self.source = source
        self.allowed_effects = None if allowed_effects is None else frozenset(allowed_effects)
        self.forbidden_effects = frozenset(forbidden_effects)
        self.taint_sources = frozenset(taint_sources)
        self.issues: dict[str, list[tuple[Verdict, str, tuple[str, ...]]]] = {
            ObligationKind.NONE_DEREF.value: [],
            ObligationKind.DIV_BY_ZERO.value: [],
            ObligationKind.INDEX_BOUNDS.value: [],
            ObligationKind.FORBIDDEN_EFFECT.value: [],
        }
        self.returns: list[AbstractValue] = []
        self.loops_seen = False
        self.unsupported = False
        self.unmodeled_state = False
        self.conservative = 0
        self.states: list[AbstractState] = []

    def initial_state(self) -> AbstractState:
        bindings: dict[str, AbstractValue] = {}
        args = [*self.function.args.posonlyargs, *self.function.args.args]
        defaults = self.function.args.defaults
        default_map = dict(zip(args[-len(defaults) :] if defaults else [], defaults, strict=False))
        for argument in args:
            kind, nullable = _annotation_kind(argument.annotation)
            default = default_map.get(argument)
            if isinstance(default, ast.Constant) and default.value is None:
                nullable = True
            taint = {argument.arg} if argument.arg in self.taint_sources else set()
            bindings[argument.arg] = AbstractValue.top(kind, nullable=nullable, taint=taint)
        for argument, default in zip(
            self.function.args.kwonlyargs, self.function.args.kw_defaults, strict=False
        ):
            kind, nullable = _annotation_kind(argument.annotation)
            if isinstance(default, ast.Constant) and default.value is None:
                nullable = True
            bindings[argument.arg] = AbstractValue.top(
                kind,
                nullable=nullable,
                taint={argument.arg} if argument.arg in self.taint_sources else (),
            )
        if self.function.args.vararg:
            bindings[self.function.args.vararg.arg] = AbstractValue.sequence((), kind="sequence")
        if self.function.args.kwarg:
            bindings[self.function.args.kwarg.arg] = AbstractValue.top("mapping")
        return AbstractState(bindings=bindings)

    def issue(self, kind: str, status: Verdict, detail: str, path: Sequence[str]) -> None:
        if (
            self.conservative
            and status is Verdict.REFUTED
            and kind
            in {
                ObligationKind.NONE_DEREF.value,
                ObligationKind.DIV_BY_ZERO.value,
                ObligationKind.INDEX_BOUNDS.value,
            }
        ):
            status = Verdict.UNKNOWN
        self.issues[kind].append((status, detail, tuple(path)))

    def _bind_unknown_target(self, target: ast.AST, state: AbstractState) -> AbstractState:
        if isinstance(target, ast.Name):
            return state.set(target.id, AbstractValue.top("unknown"))
        if isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                state = self._bind_unknown_target(item, state)
            return state
        if isinstance(target, ast.Starred):
            return self._bind_unknown_target(target.value, state)
        return state

    def _eval_comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp, state: AbstractState
    ) -> AbstractValue:
        inner = state
        effects: set[str] = set()
        taint: set[str] = set()
        for generator in node.generators:
            iterable = self.eval_expr(generator.iter, inner)
            effects.update(iterable.effects)
            taint.update(iterable.taint)
            inner = self._bind_unknown_target(generator.target, inner)
            for condition in generator.ifs:
                guard = self.eval_expr(condition, inner)
                effects.update(guard.effects)
                taint.update(guard.taint)
        if isinstance(node, ast.DictComp):
            key = self.eval_expr(node.key, inner)
            value = self.eval_expr(node.value, inner)
            effects.update(key.effects)
            effects.update(value.effects)
            taint.update(key.taint)
            taint.update(value.taint)
            kind = "dict"
        else:
            element = self.eval_expr(node.elt, inner)
            effects.update(element.effects)
            taint.update(element.taint)
            kind = "set" if isinstance(node, ast.SetComp) else "list"
        return AbstractValue.top(kind).with_effects(effects).with_taint(taint)

    def _conservative_scan(self, node: ast.AST | None) -> None:
        """Record UNKNOWN risk sites for lazy or uncalled nested scopes."""

        if node is None:
            return
        self.conservative += 1
        try:
            for child in ast.walk(node):
                line = getattr(child, "lineno", 0)
                if isinstance(child, ast.BinOp) and isinstance(child.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                    self.issue(
                        ObligationKind.DIV_BY_ZERO.value,
                        Verdict.UNKNOWN,
                        f"division in lazy/nested scope at line {line}",
                        [],
                    )
                elif isinstance(child, ast.Subscript):
                    self.issue(
                        ObligationKind.INDEX_BOUNDS.value,
                        Verdict.UNKNOWN,
                        f"subscript in lazy/nested scope at line {line}",
                        [],
                    )
                    self.issue(
                        ObligationKind.NONE_DEREF.value,
                        Verdict.UNKNOWN,
                        f"subscript in lazy/nested scope at line {line}",
                        [],
                    )
                elif isinstance(child, ast.Attribute):
                    self.issue(
                        ObligationKind.NONE_DEREF.value,
                        Verdict.UNKNOWN,
                        f"attribute in lazy/nested scope at line {line}",
                        [],
                    )
        finally:
            self.conservative -= 1

    def eval_expr(self, node: ast.AST | None, state: AbstractState) -> AbstractValue:
        if node is None:
            return AbstractValue.constant(None)
        if isinstance(node, ast.Constant):
            return AbstractValue.constant(node.value)
        if isinstance(node, ast.Name):
            value = state.get(node.id)
            if node.id in self.taint_sources:
                value = value.with_taint({node.id})
            return value
        if isinstance(node, ast.List):
            return AbstractValue.sequence([self.eval_expr(item, state) for item in node.elts], kind="list")
        if isinstance(node, ast.Tuple):
            return AbstractValue.sequence([self.eval_expr(item, state) for item in node.elts], kind="tuple")
        if isinstance(node, ast.Set):
            return AbstractValue.sequence([self.eval_expr(item, state) for item in node.elts], kind="set")
        if isinstance(node, ast.Dict):
            return AbstractValue.top("dict")
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return self._eval_comprehension(node, state)
        if isinstance(node, ast.GeneratorExp):
            self._conservative_scan(node)
            return AbstractValue.top("generator")
        if isinstance(node, ast.Lambda):
            effects: set[str] = set()
            taint: set[str] = set()
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    value = self.eval_expr(default, state)
                    effects.update(value.effects)
                    taint.update(value.taint)
            self._conservative_scan(node.body)
            return AbstractValue.top("callable").with_effects(effects).with_taint(taint)
        if isinstance(node, ast.BinOp):
            left = self.eval_expr(node.left, state)
            right = self.eval_expr(node.right, state)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if right.interval.contains_zero:
                    status = (
                        Verdict.REFUTED if right.interval.lo == right.interval.hi == 0 else Verdict.UNKNOWN
                    )
                    self.issue(
                        ObligationKind.DIV_BY_ZERO.value,
                        status,
                        f"divisor may be zero at line {getattr(node, 'lineno', 0)}",
                        [*state.path, f"{_expr_text(node.right)} != 0"],
                    )
                result_interval = (
                    left.interval.div(right.interval)
                    if isinstance(node.op, ast.Div)
                    else left.interval.floordiv(right.interval)
                    if isinstance(node.op, ast.FloorDiv)
                    else left.interval.mod(right.interval)
                )
            elif isinstance(node.op, ast.Add):
                result_interval = left.interval.add(right.interval)
            elif isinstance(node.op, ast.Sub):
                result_interval = left.interval.sub(right.interval)
            elif isinstance(node.op, ast.Mult):
                result_interval = left.interval.mul(right.interval)
            elif isinstance(node.op, ast.Pow):
                result_interval = Interval.top("float")
            else:
                result_interval = Interval.top("float")
            return AbstractValue(
                interval=result_interval,
                nullness=Nullness.NONNULL,
                kind="float"
                if isinstance(node.op, ast.Div)
                else left.kind
                if left.kind == right.kind
                else "float",
                effects=left.effects | right.effects,
                taint=left.taint | right.taint,
            )
        if isinstance(node, ast.UnaryOp):
            value = self.eval_expr(node.operand, state)
            if isinstance(node.op, ast.USub):
                return AbstractValue(
                    interval=value.interval.neg(),
                    nullness=value.nullness,
                    kind=value.kind,
                    effects=value.effects,
                    taint=value.taint,
                )
            if isinstance(node.op, ast.Not):
                return AbstractValue(
                    interval=Interval.of(0, 1, "int"), kind="bool", effects=value.effects, taint=value.taint
                )
            if isinstance(node.op, ast.UAdd):
                return value
            # Invert (~x) and any other unary operator are not modeled by a
            # faithful interval transfer function; stay at top so downstream
            # zero-division checks remain conservative.
            return AbstractValue(
                interval=Interval.top("int" if value.kind in {"int", "bool"} else "float"),
                nullness=value.nullness,
                kind=value.kind if value.kind in {"int", "bool"} else "unknown",
                effects=value.effects,
                taint=value.taint,
            )
        if isinstance(node, ast.BoolOp):
            values = [self.eval_expr(item, state) for item in node.values]
            effects: set[str] = set()
            taint: set[str] = set()
            for value in values:
                effects.update(value.effects)
                taint.update(value.taint)
            return AbstractValue(
                interval=Interval.of(0, 1, "int"),
                kind="bool",
                effects=frozenset(effects),
                taint=frozenset(taint),
            )
        if isinstance(node, ast.Compare):
            left = self.eval_expr(node.left, state)
            taint: set[str] = set(left.taint)
            effects: set[str] = set(left.effects)
            for comparator in node.comparators:
                value = self.eval_expr(comparator, state)
                taint.update(value.taint)
                effects.update(value.effects)
            return AbstractValue(
                interval=Interval.of(0, 1, "int"),
                kind="bool",
                effects=frozenset(effects),
                taint=frozenset(taint),
            )
        if isinstance(node, ast.IfExp):
            body = self.eval_expr(node.body, state)
            orelse = self.eval_expr(node.orelse, state)
            self.eval_expr(node.test, state)
            return body.join(orelse)
        if isinstance(node, ast.Attribute):
            value = self.eval_expr(node.value, state)
            if value.nullness & Nullness.NULL:
                status = Verdict.REFUTED if value.nullness == Nullness.NULL else Verdict.UNKNOWN
                self.issue(
                    ObligationKind.NONE_DEREF.value,
                    status,
                    f"attribute {node.attr} on nullable {_expr_text(node.value)}",
                    [*state.path, f"{_expr_text(node.value)} is not None"],
                )
            return AbstractValue.top("unknown").with_effects(value.effects).with_taint(value.taint)
        if isinstance(node, ast.Subscript):
            value = self.eval_expr(node.value, state)
            index = self.eval_expr(node.slice, state)
            if value.nullness & Nullness.NULL:
                status = Verdict.REFUTED if value.nullness == Nullness.NULL else Verdict.UNKNOWN
                self.issue(
                    ObligationKind.NONE_DEREF.value,
                    status,
                    f"subscript on nullable {_expr_text(node.value)}",
                    [*state.path, f"{_expr_text(node.value)} is not None"],
                )
            if value.length is not None and not index.interval.bottom:
                if index.interval.lo < 0 or index.interval.hi >= value.length:
                    status = (
                        Verdict.REFUTED
                        if index.interval.kind == "int" and index.interval.lo == index.interval.hi
                        else Verdict.UNKNOWN
                    )
                    self.issue(
                        ObligationKind.INDEX_BOUNDS.value,
                        status,
                        f"index may be outside 0..{value.length - 1}",
                        [*state.path, f"0 <= {_expr_text(node.slice)} < {value.length}"],
                    )
                result = (
                    value.elements[int(index.interval.lo)]
                    if value.elements
                    and index.interval.kind == "int"
                    and index.interval.lo == index.interval.hi
                    and 0 <= int(index.interval.lo) < len(value.elements)
                    else AbstractValue.top("unknown")
                )
            elif value.kind in {"sequence", "str", "list", "tuple"}:
                self.issue(
                    ObligationKind.INDEX_BOUNDS.value,
                    Verdict.UNKNOWN,
                    "symbolic index on sequence",
                    [*state.path, f"0 <= {_expr_text(node.slice)} < len({_expr_text(node.value)})"],
                )
                result = AbstractValue.top("unknown")
            else:
                result = AbstractValue.top("unknown")
            return result.with_effects(value.effects | index.effects).with_taint(value.taint | index.taint)
        if isinstance(node, ast.Call):
            effects = classify_effects(node)
            taint: set[str] = set()
            for arg in [*node.args, *(keyword.value for keyword in node.keywords)]:
                value = self.eval_expr(arg, state)
                taint.update(value.taint)
            func = self.eval_expr(node.func, state)
            taint.update(func.taint)
            name = _expr_text(node.func)
            if effects & self.forbidden_effects:
                self.issue(
                    ObligationKind.FORBIDDEN_EFFECT.value,
                    Verdict.REFUTED,
                    f"forbidden effect {sorted(effects & self.forbidden_effects)}",
                    state.path,
                )
            elif self.allowed_effects is not None:
                outside = effects - self.allowed_effects
                if outside:
                    self.issue(
                        ObligationKind.FORBIDDEN_EFFECT.value,
                        Verdict.REFUTED,
                        f"effect outside declared footprint: {sorted(outside)}",
                        state.path,
                    )
            if name in {"len", "bool", "any", "all"} and node.args:
                target = self.eval_expr(node.args[0], state)
                if target.length is not None:
                    return AbstractValue.constant(target.length).with_effects(effects).with_taint(taint)
                return AbstractValue.top("int").with_effects(effects).with_taint(taint)
            if name in {"int", "float", "abs", "round", "min", "max"}:
                kind = "float" if name == "float" else "int"
                return AbstractValue.top(kind).with_effects(effects).with_taint(taint)
            if name in {"str", "repr"}:
                return AbstractValue.top("str").with_effects(effects).with_taint(taint)
            if name in {"isinstance", "issubclass", "hasattr"}:
                return AbstractValue.constant(True).with_effects(effects).with_taint(taint)
            return AbstractValue.top("unknown").with_effects(effects).with_taint(taint)
        if isinstance(node, ast.JoinedStr):
            taint: set[str] = set()
            effects: set[str] = set()
            for value in node.values:
                item = self.eval_expr(value, state)
                taint.update(item.taint)
                effects.update(item.effects)
            return AbstractValue.top("str").with_effects(effects).with_taint(taint)
        if isinstance(node, ast.Lambda):
            return AbstractValue.top("callable")
        if isinstance(node, (ast.Starred, ast.Await, ast.Yield, ast.YieldFrom)):
            return self.eval_expr(getattr(node, "value", None), state)
        if isinstance(node, ast.NamedExpr):
            self.unmodeled_state = True
            value = self.eval_expr(node.value, state)
            return value
        return AbstractValue.top("unknown")

    def refine(self, state: AbstractState, test: ast.AST, truth: bool) -> AbstractState:
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self.refine(state, test.operand, not truth)
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Name):
            name = test.left.id
            operator = test.ops[0]
            comparator = test.comparators[0]
            value = self.eval_expr(name, state)
            if (
                isinstance(comparator, ast.Constant)
                and comparator.value is None
                and isinstance(operator, (ast.Is, ast.IsNot))
            ):
                is_null = isinstance(operator, ast.Is) == truth
                if is_null:
                    return state.set(name, value.nullable() if value.kind != "none" else value)
                return state.set(name, value.nonnull())
            if isinstance(comparator, ast.Constant) and isinstance(comparator.value, (int, float)):
                constant = comparator.value
                # Refining the false branch of numeric comparisons is not
                # needed for the obligations and is easy to get wrong with
                # open intervals; stay conservative there.
                if not truth:
                    return state
                if isinstance(operator, ast.Eq):
                    interval = value.interval.intersect(Interval.of(constant, constant, value.interval.kind))
                    return state.set(name, _with_interval(value, interval))
                if isinstance(operator, (ast.Gt, ast.GtE)):
                    interval = value.interval.intersect(Interval.of(constant, math.inf, value.interval.kind))
                    return state.set(name, _with_interval(value, interval))
                if isinstance(operator, (ast.Lt, ast.LtE)):
                    interval = value.interval.intersect(Interval.of(-math.inf, constant, value.interval.kind))
                    return state.set(name, _with_interval(value, interval))
                if isinstance(operator, ast.NotEq) and constant != 0:
                    return state.set(name, value.nonnull())
                # ``x != c`` cannot be represented as a single interval without
                # excluding valid values; do not narrow it.
                return state
        if isinstance(test, ast.Name):
            value = state.get(test.id)
            return state.set(test.id, value.nonnull() if truth else value.nullable())
        return state

    def exec_statements(self, statements: Sequence[ast.stmt], state: AbstractState) -> AbstractState:
        current = state
        for statement in statements:
            if current is None:
                break
            current = self.exec_statement(statement, current)
        return current

    def _assign_target(self, target: ast.AST, value: AbstractValue, state: AbstractState) -> AbstractState:
        if isinstance(target, ast.Name):
            return state.set(target.id, value)
        if isinstance(target, ast.Attribute):
            base = self.eval_expr(target.value, state)
            if base.nullness & Nullness.NULL:
                status = Verdict.REFUTED if base.nullness == Nullness.NULL else Verdict.UNKNOWN
                self.issue(
                    ObligationKind.NONE_DEREF.value,
                    status,
                    f"attribute assignment on nullable {_expr_text(target.value)}",
                    [*state.path, f"{_expr_text(target.value)} is not None"],
                )
            return state.set("__effects__", state.get("__effects__").with_effects({"state.write"}))
        if isinstance(target, ast.Subscript):
            base = self.eval_expr(target.value, state)
            index = self.eval_expr(target.slice, state)
            if base.nullness & Nullness.NULL:
                self.issue(
                    ObligationKind.NONE_DEREF.value,
                    Verdict.REFUTED if base.nullness == Nullness.NULL else Verdict.UNKNOWN,
                    f"subscript assignment on nullable {_expr_text(target.value)}",
                    [*state.path, f"{_expr_text(target.value)} is not None"],
                )
            if base.length is not None and (index.interval.lo < 0 or index.interval.hi >= base.length):
                self.issue(
                    ObligationKind.INDEX_BOUNDS.value,
                    Verdict.REFUTED if index.interval.lo == index.interval.hi else Verdict.UNKNOWN,
                    f"index may be outside 0..{base.length - 1}",
                    [*state.path, f"0 <= {_expr_text(target.slice)} < {base.length}"],
                )
            return state.set("__effects__", state.get("__effects__").with_effects({"state.write"}))
        return state

    def exec_statement(self, statement: ast.stmt, state: AbstractState) -> AbstractState:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            value = self.eval_expr(statement.value, state)
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                state = self._assign_target(target, value, state)
        elif isinstance(statement, ast.AugAssign):
            operation = ast.BinOp(left=statement.target, op=statement.op, right=statement.value)
            ast.copy_location(operation, statement)
            value = self.eval_expr(operation, state)
            state = self._assign_target(statement.target, value, state)
        elif isinstance(statement, ast.Expr):
            self.eval_expr(statement.value, state)
        elif isinstance(statement, ast.Return):
            value = self.eval_expr(statement.value, state)
            self.returns.append(value)
        elif isinstance(statement, ast.Raise):
            self.eval_expr(statement.exc, state)
            self.returns.append(AbstractValue.top("never"))
        elif isinstance(statement, ast.Assert):
            self.eval_expr(statement.test, state)
            state = self.refine(state, statement.test, True)
        elif isinstance(statement, ast.If):
            self.eval_expr(statement.test, state)
            then_state = self.refine(state, statement.test, True).with_path(_expr_text(statement.test))
            else_state = self.refine(state, statement.test, False).with_path(
                f"not ({_expr_text(statement.test)})"
            )
            then_out = self.exec_statements(statement.body, then_state)
            else_out = self.exec_statements(statement.orelse, else_state)
            if _terminates(statement.body) and not _terminates(statement.orelse):
                state = else_out
            elif _terminates(statement.orelse) and not _terminates(statement.body):
                state = then_out
            else:
                state = then_out.join(else_out)
        elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            self.loops_seen = True
            if isinstance(statement, (ast.For, ast.AsyncFor)):
                iterable = self.eval_expr(statement.iter, state)
                if isinstance(statement.target, ast.Name):
                    element = iterable.elements[0] if iterable.elements else AbstractValue.top("unknown")
                    state = state.set(statement.target.id, element)
            else:
                self.eval_expr(statement.test, state)
            body_state = self.exec_statements(statement.body, state)
            state = state.join(body_state)
            if statement.orelse:
                state = self.exec_statements(statement.orelse, state)
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                self.eval_expr(item.context_expr, state)
                if isinstance(item.optional_vars, ast.Name):
                    state = state.set(item.optional_vars.id, AbstractValue.top("unknown"))
            state = state.set("__effects__", state.get("__effects__").with_effects({"with"}))
            state = self.exec_statements(statement.body, state)
        elif isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
            body_out = self.exec_statements(statement.body, state)
            handler_states = []
            for handler in statement.handlers:
                if handler.type:
                    self.eval_expr(handler.type, state)
                handler_state = state.with_path(
                    f"except {ast.unparse(handler.type) if handler.type else '*'}"
                )
                if handler.name:
                    handler_state = handler_state.set(handler.name, AbstractValue.top("exception"))
                handler_states.append(self.exec_statements(handler.body, handler_state))
            if statement.orelse:
                body_out = self.exec_statements(statement.orelse, body_out)
            if statement.finalbody:
                body_out = self.exec_statements(statement.finalbody, body_out)
                handler_states = [self.exec_statements(statement.finalbody, item) for item in handler_states]
            state = body_out
            for handler_state in handler_states:
                state = state.join(handler_state)
        elif isinstance(statement, ast.Match):
            self.eval_expr(statement.subject, state)
            states: list[AbstractState] = []
            for case in statement.cases:
                if case.guard:
                    self.eval_expr(case.guard, state)
                states.append(
                    self.exec_statements(case.body, state.with_path(f"case {_expr_text(case.pattern)}"))
                )
            if states:
                state = states[0]
                for item in states[1:]:
                    state = state.join(item)
        elif isinstance(statement, (ast.Break, ast.Continue, ast.Pass, ast.Global, ast.Nonlocal)):
            pass
        else:
            for child in ast.iter_child_nodes(statement):
                if isinstance(child, ast.expr):
                    self.eval_expr(child, state)
        return state

    def run(self) -> WPResult:
        initial = self.initial_state()
        final = self.exec_statements(self.function.body, initial)
        self.states.append(final)
        obligations: list[Obligation] = []
        preconditions: dict[str, tuple[str, ...]] = {}
        for kind, entries in self.issues.items():
            if not entries:
                status = Verdict.PROVED
                detail = "no violation site"
            else:
                worst = max(entries, key=lambda item: _issue_rank(item[0]))
                status = worst[0]
                detail = worst[1]
                if self.loops_seen and status is Verdict.PROVED:
                    status = Verdict.UNKNOWN
                    detail = "loop invariant not established"
            if (
                self.unmodeled_state
                and status is Verdict.PROVED
                and kind
                in {
                    ObligationKind.NONE_DEREF.value,
                    ObligationKind.DIV_BY_ZERO.value,
                    ObligationKind.INDEX_BOUNDS.value,
                }
            ):
                status = Verdict.UNKNOWN
                detail = "assignment expression not modeled by V1"
            if entries and not preconditions.get(kind):
                preconditions[kind] = tuple(entries[-1][2])
            if kind == ObligationKind.FORBIDDEN_EFFECT.value:
                effects = set(final.effects)
                for value in final.bindings.values():
                    effects.update(value.effects)
                if effects & self.forbidden_effects:
                    status = Verdict.REFUTED
                    detail = f"forbidden effects: {sorted(effects & self.forbidden_effects)}"
                elif self.allowed_effects is not None and effects - self.allowed_effects:
                    status = Verdict.REFUTED
                    detail = f"effects outside footprint: {sorted(effects - self.allowed_effects)}"
                elif not effects and status is not Verdict.REFUTED:
                    status = Verdict.PROVED
                    detail = "no effects"
            obligations.append(
                Obligation(
                    kind=kind,
                    status=status,
                    subject=self.function.name,
                    detail=detail,
                    validator="V1",
                )
            )
        return WPResult(
            function=self.function.name,
            obligations=tuple(obligations),
            preconditions=preconditions,
            return_values=tuple(self.returns),
            loops_seen=self.loops_seen,
            metadata={"unsupported": self.unsupported},
        )


def _with_interval(value: AbstractValue, interval: Interval) -> AbstractValue:
    return AbstractValue(
        interval=interval,
        nullness=value.nullness,
        kind=value.kind,
        effects=value.effects,
        taint=value.taint,
        elements=value.elements,
        sequence_length=value.sequence_length,
    )


def _expr_text(node: ast.AST | None) -> str:
    if node is None:
        return "<none>"
    try:
        return ast.unparse(node)
    except Exception:
        return f"<{type(node).__name__}>"


def _terminates(statements: Sequence[ast.stmt]) -> bool:
    for statement in statements:
        if isinstance(statement, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
            return True
        if isinstance(statement, ast.If) and _terminates(statement.body) and _terminates(statement.orelse):
            return True
    return False


def _find_function(tree: ast.Module) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node
    return None


class AbstractWP:
    """Stateful V1 analyzer; one instance may be reused across functions."""

    def __init__(
        self,
        *,
        allowed_effects: Iterable[str] | None = None,
        forbidden_effects: Iterable[str] = FORBIDDEN_EFFECTS,
        taint_sources: Iterable[str] = (),
        use_native: bool = True,
    ) -> None:
        self.allowed_effects = None if allowed_effects is None else frozenset(allowed_effects)
        self.forbidden_effects = frozenset(forbidden_effects)
        self.taint_sources = frozenset(taint_sources)
        self.use_native = use_native

    def analyze(
        self,
        function: ast.FunctionDef | ast.AsyncFunctionDef | str,
        source: str | None = None,
        *,
        qualname: str = "",
        taint_sources: Iterable[str] | None = None,
    ) -> WPResult:
        started = time.perf_counter()
        node: ast.FunctionDef | ast.AsyncFunctionDef | None
        if isinstance(function, str):
            text = source if source is not None else function
            tree = ast.parse(text)
            node = _find_function(tree)
            if node is None:
                raise ValueError("source contains no function")
            function_source = text
        else:
            node = function
            function_source = source if source is not None else ast.unparse(function)
        interpreter = _Interpreter(
            node,
            function_source,
            allowed_effects=self.allowed_effects,
            forbidden_effects=self.forbidden_effects,
            taint_sources=self.taint_sources | frozenset(taint_sources or ()),
        )
        result = interpreter.run()
        return WPResult(
            function=qualname or node.name,
            obligations=result.obligations,
            preconditions=result.preconditions,
            return_values=result.return_values,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            loops_seen=result.loops_seen,
            metadata=result.metadata,
        )

    __call__ = analyze


def analyze_function(
    function: ast.FunctionDef | ast.AsyncFunctionDef | str,
    source: str | None = None,
    *,
    allowed_effects: Iterable[str] | None = None,
    forbidden_effects: Iterable[str] = FORBIDDEN_EFFECTS,
    taint_sources: Iterable[str] = (),
    qualname: str = "",
) -> WPResult:
    return AbstractWP(
        allowed_effects=allowed_effects,
        forbidden_effects=forbidden_effects,
        taint_sources=taint_sources,
    ).analyze(function, source, qualname=qualname)
