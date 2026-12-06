"""V2 residual SMT encoder for the three symbolic obligation classes.

V1's abstract interpreter is fast but deliberately imprecise around symbolic
divisors, symbolic indices, and nullable values.  V2 encodes exactly those
residual sites with Z3's quantifier-free integer/real theory under a hard
200 ms budget.  Z3 is optional: when it is not installed every residual stays
``UNKNOWN`` and the ladder simply proceeds to V3/V4.

The encoder is path-sensitive for straight-line code, ``if``/``else``,
``assert``, and the entry condition of loops.  It intentionally does not prove
loop invariants; loop-carried facts are dropped at the back edge, which keeps
the result sound (UNKNOWN rather than a false proof).
"""

from __future__ import annotations

import ast
import contextlib
import math
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .certificate import Obligation, ObligationKind, Verdict
from .delta_ir import FunctionSlice

__all__ = [
    "DEFAULT_TIMEOUT_MS",
    "SMTCheck",
    "SMTResult",
    "SMTVerifier",
    "analyze_function_smt",
    "refine_obligations",
    "smt_available",
    "z3_module",
]

DEFAULT_TIMEOUT_MS = 200.0
_SUPPORTED = frozenset(
    {
        ObligationKind.NONE_DEREF.value,
        ObligationKind.DIV_BY_ZERO.value,
        ObligationKind.INDEX_BOUNDS.value,
    }
)

_Z3_LOCK = threading.RLock()
_Z3_STATE: dict[str, Any] = {"loaded": False, "module": None}


def z3_module() -> Any | None:
    """Lazily import Z3 once.  Import failure is a normal deployment mode."""

    with _Z3_LOCK:
        if _Z3_STATE["loaded"]:
            return _Z3_STATE["module"]
        _Z3_STATE["loaded"] = True
        try:
            import z3  # type: ignore import-not-found
        except (ImportError, OSError):
            z3 = None
        _Z3_STATE["module"] = z3
        return z3


def smt_available() -> bool:
    return z3_module() is not None


@dataclass(frozen=True)
class SMTCheck:
    """One reachability query: ``path and violation`` must be unsatisfiable."""

    kind: str
    line: int
    expression: str
    path: tuple[str, ...] = ()
    verdict: Verdict = Verdict.UNKNOWN
    reason: str = ""
    model: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "line": self.line,
            "expression": self.expression,
            "path": list(self.path),
            "verdict": self.verdict.value,
            "reason": self.reason,
            "model": self.model,
        }


@dataclass(frozen=True)
class SMTResult:
    obligations: tuple[Obligation, ...] = ()
    checks: tuple[SMTCheck, ...] = ()
    elapsed_ms: float = 0.0
    timed_out: bool = False
    available: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def status(self, kind: str) -> Verdict:
        for obligation in self.obligations:
            if obligation.kind == kind:
                return obligation.status
        return Verdict.UNKNOWN

    def as_dict(self) -> dict[str, Any]:
        return {
            "obligations": [item.as_dict() for item in self.obligations],
            "checks": [item.as_dict() for item in self.checks],
            "elapsed_ms": self.elapsed_ms,
            "timed_out": self.timed_out,
            "available": self.available,
            "metadata": dict(self.metadata),
        }


def _annotation_kind(annotation: ast.AST | None) -> str:
    if annotation is None:
        return "int"
    text = ast.unparse(annotation)
    if "bool" in text:
        return "bool"
    if "float" in text or "complex" in text:
        return "real"
    return "int"


def _all_args(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    args = [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]
    if function.args.vararg:
        args.append(function.args.vararg)
    if function.args.kwarg:
        args.append(function.args.kwarg)
    return args


def _nullable_params(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    nullable: set[str] = set()
    positional = [*function.args.posonlyargs, *function.args.args]
    defaults = function.args.defaults
    for argument, default in zip(positional[-len(defaults) :] if defaults else [], defaults, strict=False):
        if isinstance(default, ast.Constant) and default.value is None:
            nullable.add(argument.arg)
    for argument, default in zip(function.args.kwonlyargs, function.args.kw_defaults, strict=False):
        if isinstance(default, ast.Constant) and default.value is None:
            nullable.add(argument.arg)
    for argument in _all_args(function):
        annotation = argument.annotation
        if annotation is not None and "None" in ast.unparse(annotation):
            nullable.add(argument.arg)
    return nullable


def _expr_text(node: ast.AST | None) -> str:
    if node is None:
        return "<none>"
    try:
        return ast.unparse(node)
    except Exception:
        return f"<{type(node).__name__}>"


def _truthy(value: Any, z3: Any) -> Any:
    """Best-effort Python truthiness for path constraints."""

    if isinstance(value, bool):
        return z3.BoolVal(value)
    if isinstance(value, int):
        return z3.BoolVal(value != 0)
    try:
        if z3.is_bool(value):
            return value
    except Exception:
        pass
    return value != 0


def _block_terminates(statements: Sequence[ast.stmt]) -> bool:
    """Whether control cannot fall through a block due to return/raise."""

    for statement in statements:
        if isinstance(statement, (ast.Return, ast.Raise)):
            return True
        if (
            isinstance(statement, ast.If)
            and _block_terminates(statement.body)
            and _block_terminates(statement.orelse)
        ):
            return True
    return False


class _Encoder:
    def __init__(self, function: ast.FunctionDef | ast.AsyncFunctionDef, z3: Any) -> None:
        self.function = function
        self.z3 = z3
        self.symbols: dict[tuple[str, str], Any] = {}
        self.nullable = _nullable_params(function)
        self.sorts = {argument.arg: _annotation_kind(argument.annotation) for argument in _all_args(function)}
        self.checks: list[SMTCheck] = []
        self._raw_checks: list[tuple[int, Any, tuple[Any, ...]]] = []
        self.lengths: dict[str, int] = {}
        self.constants: dict[str, Any] = {}
        self.none_states: dict[str, bool] = {}
        self.depth = 0

    # -- symbols ---------------------------------------------------------
    def symbol(self, name: str, sort: str = "int") -> Any:
        key = (name, sort)
        if key not in self.symbols:
            z3 = self.z3
            if sort == "bool":
                self.symbols[key] = z3.Bool(f"{name}_b")
            elif sort == "real":
                self.symbols[key] = z3.Real(f"{name}_r")
            else:
                self.symbols[key] = z3.Int(f"{name}_i")
        return self.symbols[key]

    def none_atom(self, name: str) -> Any:
        key = (f"{name}.__none__", "bool")
        if key not in self.symbols:
            self.symbols[key] = self.z3.Bool(f"{name}_is_none")
        return self.symbols[key]

    def _sort_for_name(self, name: str) -> str:
        if name in self.constants:
            value = self.constants[name]
            if isinstance(value, bool):
                return "bool"
            if isinstance(value, float):
                return "real"
            return "int"
        return self.sorts.get(name, "int")

    # -- expression encoding --------------------------------------------
    def expression(self, node: ast.AST | None) -> Any | None:
        if node is None:
            return None
        z3 = self.z3
        try:
            if isinstance(node, ast.Constant):
                value = node.value
                if value is None or isinstance(value, (str, bytes, complex)):
                    return None
                if isinstance(value, bool):
                    return z3.BoolVal(value)
                if isinstance(value, int):
                    return z3.IntVal(value)
                if isinstance(value, float) and math.isfinite(value):
                    return z3.RealVal(value)
                return None
            if isinstance(node, ast.Name):
                if node.id == "True":
                    return z3.BoolVal(True)
                if node.id == "False":
                    return z3.BoolVal(False)
                if node.id in self.constants:
                    return self.expression(ast.Constant(value=self.constants[node.id]))
                return self.symbol(node.id, self._sort_for_name(node.id))
            if isinstance(node, ast.UnaryOp):
                value = self.expression(node.operand)
                if value is None:
                    return None
                if isinstance(node.op, ast.USub):
                    return -value
                if isinstance(node.op, ast.UAdd):
                    return value
                if isinstance(node.op, ast.Not):
                    return z3.Not(_truthy(value, z3))
                return None
            if isinstance(node, ast.BinOp):
                left = self.expression(node.left)
                right = self.expression(node.right)
                if left is None or right is None:
                    return None
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if isinstance(node.op, ast.FloorDiv):
                    return left / right
                if isinstance(node.op, ast.Mod):
                    return left % right
                if isinstance(node.op, ast.Pow) and (
                    isinstance(node.right, ast.Constant)
                    and isinstance(node.right.value, int)
                    and 0 <= node.right.value <= 8
                ):
                    result = left
                    for _ in range(int(node.right.value) - 1):
                        result = result * left
                    return result if node.right.value else z3.IntVal(1)
                return None
            if isinstance(node, ast.Compare):
                left = self.expression(node.left)
                if left is None:
                    return None
                clauses = []
                current = left
                for operator, comparator in zip(node.ops, node.comparators, strict=False):
                    right = self.expression(comparator)
                    if right is None:
                        # ``x is None`` is encoded with the nullability atom.
                        if isinstance(comparator, ast.Constant) and comparator.value is None:
                            atoms = [
                                self.none_atom(item.id)
                                for item in ast.walk(node.left)
                                if isinstance(item, ast.Name)
                            ]
                            if not atoms:
                                return None
                            atom = atoms[0]
                            if isinstance(operator, ast.IsNot):
                                clauses.append(z3.Not(atom))
                            else:
                                clauses.append(atom)
                            current = right
                            continue
                        return None
                    if isinstance(operator, ast.Eq):
                        clauses.append(current == right)
                    elif isinstance(operator, ast.NotEq):
                        clauses.append(current != right)
                    elif isinstance(operator, ast.Lt):
                        clauses.append(current < right)
                    elif isinstance(operator, ast.LtE):
                        clauses.append(current <= right)
                    elif isinstance(operator, ast.Gt):
                        clauses.append(current > right)
                    elif isinstance(operator, ast.GtE):
                        clauses.append(current >= right)
                    elif isinstance(operator, (ast.Is, ast.IsNot)):
                        clauses.append(current == right if isinstance(operator, ast.Is) else current != right)
                    else:
                        return None
                    current = right
                if not clauses:
                    return None
                return z3.And(*clauses)
            if isinstance(node, ast.BoolOp):
                values = [self.expression(item) for item in node.values]
                if any(value is None for value in values):
                    return None
                if isinstance(node.op, ast.And):
                    return z3.And(*[_truthy(value, z3) for value in values])
                if isinstance(node.op, ast.Or):
                    return z3.Or(*[_truthy(value, z3) for value in values])
                return None
            if isinstance(node, ast.IfExp):
                test = self.expression(node.test)
                body = self.expression(node.body)
                orelse = self.expression(node.orelse)
                if test is None or body is None or orelse is None:
                    return None
                return z3.If(_truthy(test, z3), body, orelse)
            if isinstance(node, ast.Call):
                name = _expr_text(node.func)
                if name in {"len", "bool"} and len(node.args) == 1:
                    target = node.args[0]
                    if isinstance(target, ast.Name) and target.id in self.lengths:
                        return z3.IntVal(self.lengths[target.id])
                    if isinstance(target, ast.Constant) and isinstance(
                        target.value, (str, bytes, list, tuple)
                    ):
                        return z3.IntVal(len(target.value))
                    return None
                if name in {"int", "abs"} and len(node.args) == 1:
                    value = self.expression(node.args[0])
                    if value is None:
                        return None
                    if name == "int":
                        return value
                    return z3.If(value >= 0, value, -value)
                return None
            if isinstance(node, ast.Subscript):
                return None
        except (AttributeError, TypeError, ValueError, ZeroDivisionError, self.z3.Z3Exception):
            return None
        return None

    def bool_expression(self, node: ast.AST | None) -> Any | None:
        value = self.expression(node)
        if value is None:
            return None
        z3 = self.z3
        if isinstance(value, bool):
            return z3.BoolVal(value)
        if isinstance(node, ast.Name):
            return self.symbol(node.id, "bool")
        return _truthy(value, z3)

    # -- statement walk --------------------------------------------------
    def add_check(
        self,
        kind: str,
        line: int,
        expression: str,
        condition: Any,
        path: Sequence[Any],
        path_text: Sequence[str],
    ) -> None:
        self.checks.append(
            SMTCheck(
                kind=kind,
                line=line,
                expression=expression,
                path=tuple(path_text),
            )
        )
        # Store the raw solver query separately; SMTCheck stays serializable.
        self._raw_checks.append((len(self.checks) - 1, condition, tuple(path)))

    def walk(self, statements: Sequence[ast.stmt], path: list[Any], path_text: list[str]) -> None:
        self.depth += 1
        if self.depth > 40:
            self.depth -= 1
            return
        for statement in statements:
            # An early return/raise makes the statements after an ``if``
            # reachable only through the other branch.  Capture the condition
            # before walking either branch changes constant/length state.
            body_exit = isinstance(statement, ast.If) and _block_terminates(statement.body)
            else_exit = isinstance(statement, ast.If) and _block_terminates(statement.orelse)
            continuation_test = None
            if body_exit != else_exit:
                continuation_test = self.bool_expression(statement.test)
            self.walk_statement(statement, path, path_text)
            if body_exit and else_exit:
                break
            if continuation_test is not None:
                truth = _truthy(continuation_test, self.z3)
                condition = self.z3.Not(truth) if body_exit else truth
                text = _expr_text(statement.test)
                path.append(condition)
                path_text.append(f"not ({text})" if body_exit else text)
        self.depth -= 1

    def walk_statement(self, statement: ast.stmt, path: list[Any], path_text: list[str]) -> None:
        z3 = self.z3
        line = int(getattr(statement, "lineno", 0) or 0)
        if isinstance(statement, ast.Assign):
            value = self.expression(statement.value)
            length = self._literal_length(statement.value)
            for target in statement.targets:
                if not isinstance(target, ast.Name):
                    continue
                name = target.id
                if value is not None:
                    self.constants.pop(name, None)
                    if isinstance(statement.value, ast.Constant) and not isinstance(
                        statement.value.value, (str, bytes)
                    ):
                        self.constants[name] = statement.value.value
                else:
                    self.constants.pop(name, None)
                if length is not None:
                    self.lengths[name] = length
                else:
                    self.lengths.pop(name, None)
                if isinstance(statement.value, ast.Constant) and statement.value.value is None:
                    self.none_states[name] = True
                elif value is not None:
                    self.none_states[name] = False
                if name in self.nullable:
                    atom = self.none_atom(name)
                    path.append(atom if self.none_states.get(name) else z3.Not(atom))
                    path_text.append(
                        f"{name} is None" if self.none_states.get(name) else f"{name} is not None"
                    )
            return
        if isinstance(statement, ast.AnnAssign):
            if statement.value is not None:
                self.walk_statement(
                    ast.Assign(targets=[statement.target], value=statement.value, lineno=line),
                    path,
                    path_text,
                )
            return
        if isinstance(statement, ast.AugAssign):
            return
        if isinstance(statement, ast.Expr):
            self.eval_with_sites(statement.value, path, path_text)
            return
        if isinstance(statement, ast.Return):
            self.eval_with_sites(statement.value, path, path_text)
            return
        if isinstance(statement, ast.Raise):
            self.eval_with_sites(statement.exc, path, path_text)
            return
        if isinstance(statement, ast.Assert):
            self.eval_with_sites(statement.test, path, path_text)
            test = self.bool_expression(statement.test)
            if test is not None:
                path.append(_truthy(test, z3))
                path_text.append(_expr_text(statement.test))
            return
        if isinstance(statement, ast.If):
            self.eval_with_sites(statement.test, path, path_text)
            test = self.bool_expression(statement.test)
            then_path = list(path)
            then_text = list(path_text)
            else_path = list(path)
            else_text = list(path_text)
            if test is not None:
                truth = _truthy(test, z3)
                then_path.append(truth)
                then_text.append(_expr_text(statement.test))
                else_path.append(z3.Not(truth))
                else_text.append(f"not ({_expr_text(statement.test)})")
            before_lengths = dict(self.lengths)
            before_constants = dict(self.constants)
            self.walk(statement.body, then_path, then_text)
            then_lengths = dict(self.lengths)
            then_constants = dict(self.constants)
            self.lengths = dict(before_lengths)
            self.constants = dict(before_constants)
            self.walk(statement.orelse, else_path, else_text)
            else_lengths = dict(self.lengths)
            else_constants = dict(self.constants)
            self.lengths = {
                key: value for key, value in then_lengths.items() if else_lengths.get(key) == value
            }
            self.constants = {
                key: value for key, value in then_constants.items() if else_constants.get(key) == value
            }
            return
        if isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            if isinstance(statement, ast.While):
                self.eval_with_sites(statement.test, path, path_text)
                test = self.bool_expression(statement.test)
                body_path = list(path)
                body_text = list(path_text)
                if test is not None:
                    body_path.append(_truthy(test, z3))
                    body_text.append(_expr_text(statement.test))
                self.walk(statement.body, body_path, body_text)
            else:
                self.eval_with_sites(statement.iter, path, path_text)
                self.walk(statement.body, list(path), list(path_text))
            self.walk(statement.orelse, list(path), list(path_text))
            if isinstance(statement, (ast.For, ast.AsyncFor)) and isinstance(statement.target, ast.Name):
                self.lengths.pop(statement.target.id, None)
                self.constants.pop(statement.target.id, None)
            return
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                self.eval_with_sites(item.context_expr, path, path_text)
                if isinstance(item.optional_vars, ast.Name):
                    self.lengths.pop(item.optional_vars.id, None)
                    self.constants.pop(item.optional_vars.id, None)
            self.walk(statement.body, list(path), list(path_text))
            return
        if isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
            self.walk(statement.body, list(path), list(path_text))
            for handler in statement.handlers:
                self.walk(handler.body, list(path), list(path_text))
            self.walk(statement.orelse, list(path), list(path_text))
            self.walk(statement.finalbody, list(path), list(path_text))
            return
        if isinstance(statement, ast.Match):
            self.eval_with_sites(statement.subject, path, path_text)
            for case in statement.cases:
                if case.guard is not None:
                    self.eval_with_sites(case.guard, path, path_text)
                self.walk(case.body, list(path), list(path_text))
            return
        # Generic expression statements and nested definitions are not risks.
        for child in ast.iter_child_nodes(statement):
            if isinstance(child, ast.expr):
                self.eval_with_sites(child, path, path_text)

    @staticmethod
    def _literal_length(node: ast.AST | None) -> int | None:
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return len(node.elts)
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            return len(node.value)
        return None

    def eval_with_sites(self, node: ast.AST | None, path: list[Any], path_text: list[str]) -> None:
        """Evaluate an expression and register every embedded risk site."""

        if node is None:
            return
        z3 = self.z3
        for child in ast.walk(node):
            line = int(getattr(child, "lineno", 0) or 0)
            if isinstance(child, ast.BinOp) and isinstance(child.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                divisor = self.expression(child.right)
                if divisor is not None:
                    self.add_check(
                        ObligationKind.DIV_BY_ZERO.value,
                        line,
                        f"{_expr_text(child.left)} / {_expr_text(child.right)}",
                        divisor == 0,
                        path,
                        path_text,
                    )
            elif isinstance(child, ast.Subscript):
                index = self.expression(child.slice)
                length = self._subscript_length(child.value)
                if index is not None and length is not None:
                    self.add_check(
                        ObligationKind.INDEX_BOUNDS.value,
                        line,
                        _expr_text(child),
                        z3.Or(index < -length, index >= length),
                        path,
                        path_text,
                    )
                if isinstance(child.value, ast.Name) and child.value.id in self.nullable:
                    self.add_check(
                        ObligationKind.NONE_DEREF.value,
                        line,
                        _expr_text(child),
                        self.none_atom(child.value.id),
                        path,
                        path_text,
                    )
            elif isinstance(child, (ast.Attribute, ast.Call)):
                base = child.value if isinstance(child, ast.Attribute) else child.func
                if isinstance(base, ast.Name) and base.id in self.nullable:
                    atom = self.none_atom(base.id)
                    self.add_check(
                        ObligationKind.NONE_DEREF.value,
                        line,
                        _expr_text(child),
                        atom,
                        path,
                        path_text,
                    )

    def _subscript_length(self, node: ast.AST) -> int | None:
        if isinstance(node, (ast.List, ast.Tuple)):
            return len(node.elts)
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            return len(node.value)
        if isinstance(node, ast.Name) and node.id in self.lengths:
            return self.lengths[node.id]
        if isinstance(node, ast.Call) and _expr_text(node.func) == "len" and len(node.args) == 1:
            return self._subscript_length(node.args[0])
        return None


class SMTVerifier:
    """Refine V1 residuals with a bounded Z3 query per risk site."""

    def __init__(self, timeout_ms: float = DEFAULT_TIMEOUT_MS) -> None:
        self.timeout_ms = max(1.0, float(timeout_ms))

    @property
    def available(self) -> bool:
        return smt_available()

    def refine(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        obligations: Iterable[Obligation] = (),
        *,
        source: str | None = None,
        subject: str = "",
    ) -> SMTResult:
        started = time.perf_counter()
        node, _function_source = _resolve(function, source)
        subject = subject or getattr(function, "qualname", "") or node.name
        pending = tuple(obligations)
        z3 = z3_module()
        if z3 is None:
            elapsed = (time.perf_counter() - started) * 1000.0
            return SMTResult(
                obligations=pending,
                elapsed_ms=elapsed,
                available=False,
                metadata={"reason": "z3 is not installed"},
            )
        encoder = _Encoder(node, z3)
        encoder.walk(node.body, [], [])
        checks = list(encoder.checks)
        deadline = started + self.timeout_ms / 1000.0
        timed_out = False
        resolved: dict[int, tuple[Verdict, str, str]] = {}
        for index, condition, path in encoder._raw_checks:
            remaining = (deadline - time.perf_counter()) * 1000.0
            if remaining <= 0:
                timed_out = True
                resolved[index] = (Verdict.UNKNOWN, "SMT timeout budget exhausted", "")
                continue
            solver = z3.Solver()
            with contextlib.suppress(z3.Z3Exception):
                solver.set(timeout=max(1, int(remaining)))
            try:
                solver.add(*path)
                solver.add(condition)
                outcome = solver.check()
            except z3.Z3Exception:
                resolved[index] = (Verdict.UNKNOWN, "solver rejected the encoding", "")
                continue
            if outcome == z3.sat:
                resolved[index] = (
                    Verdict.REFUTED,
                    "satisfiable violation path",
                    str(solver.model()),
                )
            elif outcome == z3.unsat:
                resolved[index] = (Verdict.PROVED, "no reachable violation", "")
            else:
                timed_out = True
                resolved[index] = (Verdict.UNKNOWN, "solver returned unknown", "")
        checks = [
            SMTCheck(
                kind=check.kind,
                line=check.line,
                expression=check.expression,
                path=check.path,
                verdict=resolved.get(index, (Verdict.UNKNOWN, "", ""))[0],
                reason=resolved.get(index, (Verdict.UNKNOWN, "", ""))[1],
                model=resolved.get(index, (Verdict.UNKNOWN, "", ""))[2],
            )
            for index, check in enumerate(checks)
        ]
        by_kind: dict[str, list[SMTCheck]] = {}
        for check in checks:
            by_kind.setdefault(check.kind, []).append(check)
        refined: list[Obligation] = []
        for obligation in pending:
            if obligation.kind not in _SUPPORTED or obligation.status is not Verdict.UNKNOWN:
                refined.append(obligation)
                continue
            candidates = by_kind.get(obligation.kind, ())
            if not candidates:
                refined.append(
                    obligation.with_status(
                        Verdict.UNKNOWN,
                        validator="V2",
                        detail="no SMT-encodable site remains after V1",
                    )
                )
                continue
            if any(item.verdict is Verdict.REFUTED for item in candidates):
                worst = next(item for item in candidates if item.verdict is Verdict.REFUTED)
                refined.append(
                    obligation.with_status(
                        Verdict.REFUTED,
                        validator="V2",
                        detail=f"line {worst.line}: {worst.reason}",
                        evidence=(f"line {worst.line}: {worst.expression}", worst.model[:500]),
                    )
                )
            elif all(item.verdict is Verdict.PROVED for item in candidates):
                refined.append(
                    obligation.with_status(
                        Verdict.PROVED,
                        validator="V2",
                        detail=f"{len(candidates)} path-sensitive site(s) unsatisfiable",
                        evidence=tuple(f"line {item.line}: {item.expression}" for item in candidates),
                    )
                )
            else:
                unknown = next(item for item in candidates if item.verdict is Verdict.UNKNOWN)
                refined.append(
                    obligation.with_status(
                        Verdict.UNKNOWN,
                        validator="V2",
                        detail=f"line {unknown.line}: {unknown.reason or 'solver unknown'}",
                    )
                )
        elapsed = (time.perf_counter() - started) * 1000.0
        if elapsed > self.timeout_ms:
            timed_out = True
        return SMTResult(
            obligations=tuple(refined),
            checks=tuple(checks),
            elapsed_ms=elapsed,
            timed_out=timed_out,
            available=True,
            metadata={
                "subject": subject,
                "budget_ms": self.timeout_ms,
                "checks": len(checks),
            },
        )

    def __call__(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        obligations: Iterable[Obligation] = (),
        *,
        source: str | None = None,
        subject: str = "",
    ) -> SMTResult:
        return self.refine(function, obligations, source=source, subject=subject)


def _resolve(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    source: str | None,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]:
    if isinstance(function, FunctionSlice):
        function_source = source or function.after_source or function.before_source
        tree = ast.parse(function_source)
        lowered = {
            item.name: item
            for item in ast.walk(tree)
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        node = lowered.get(function.name)
        if node is None:
            node = next(
                (
                    item
                    for item in ast.walk(tree)
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                ),
                None,
            )
        if node is None:
            raise ValueError("delta slice contains no function body")
        return node, function_source
    if isinstance(function, str):
        function_source = function
        tree = ast.parse(function)
    else:
        node = function
        function_source = source if source is not None else ast.unparse(function)
        return node, function_source
    node = next(
        (item for item in ast.walk(tree) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if node is None:
        raise ValueError("source contains no function")
    return node, function_source


def refine_obligations(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    obligations: Iterable[Obligation],
    *,
    source: str | None = None,
    timeout_ms: float = DEFAULT_TIMEOUT_MS,
) -> SMTResult:
    return SMTVerifier(timeout_ms=timeout_ms).refine(function, obligations, source=source)


def analyze_function_smt(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    obligations: Iterable[Obligation] = (),
    *,
    source: str | None = None,
    timeout_ms: float = DEFAULT_TIMEOUT_MS,
) -> SMTResult:
    return refine_obligations(function, obligations, source=source, timeout_ms=timeout_ms)
