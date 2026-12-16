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
_MISSING = object()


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


def _z3_sort_of(value: Any) -> Any | None:
    try:
        return value.sort()
    except Exception:
        return None


def _z3_same_sort(left: Any, right: Any) -> bool:
    left_sort = _z3_sort_of(left)
    right_sort = _z3_sort_of(right)
    if left_sort is None or right_sort is None:
        return False
    return left_sort == right_sort


def _z3_is_int(value: Any) -> bool:
    z3 = z3_module()
    if z3 is None:
        return False
    sort = _z3_sort_of(value)
    return sort is not None and sort == z3.IntSort()


def _block_terminates(statements: Sequence[ast.stmt]) -> bool:
    """Whether control cannot fall through a block.

    ``break``/``continue`` also leave the current block (into the enclosing
    loop), so no statement after them in the same block can execute.
    """

    for statement in statements:
        if isinstance(statement, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return True
        if (
            isinstance(statement, ast.If)
            and _block_terminates(statement.body)
            and _block_terminates(statement.orelse)
        ):
            return True
    return False


def _collect_assigned_names(nodes: Iterable[ast.AST]) -> set[str]:
    """Names rebound anywhere below ``nodes`` (over-approximation is fine)."""

    names: set[str] = set()

    class _Visitor(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            if not isinstance(node.ctx, ast.Load):
                names.add(node.id)

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
            if node.name:
                names.add(node.name)
            self.generic_visit(node)

        def visit_MatchAs(self, node: ast.MatchAs) -> None:
            if node.name:
                names.add(node.name)
            self.generic_visit(node)

        def visit_MatchStar(self, node: ast.MatchStar) -> None:
            if node.name:
                names.add(node.name)
            self.generic_visit(node)

        def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
            if node.rest:
                names.add(node.rest)
            self.generic_visit(node)

        def visit_Import(self, node: ast.Import) -> None:
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            for alias in node.names:
                names.add(alias.asname or alias.name)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            names.add(node.name)
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            names.add(node.name)
            self.generic_visit(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            names.add(node.name)
            self.generic_visit(node)

    visitor = _Visitor()
    for node in nodes:
        visitor.visit(node)
    return names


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
        # ``none_env[name]`` is a Bool expression that is true exactly when the
        # current binding of ``name`` is ``None``.  ``None`` means unknown.
        self.none_env: dict[str, Any | None] = {}
        # Explicit symbolic bindings for names reassigned by statements.  A
        # ``None`` binding means the current value is not SMT-encodable and any
        # downstream site using it must stay conservative.
        self.env: dict[str, Any | None] = {}
        self._unknown_checks: dict[int, str] = {}
        self._fresh_counter = 0
        self.truncated = False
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

    def fresh_symbol(self, name: str, sort: str = "int") -> Any:
        self._fresh_counter += 1
        label = f"{name}_v{self._fresh_counter}"
        if sort == "bool":
            return self.z3.Bool(f"{label}_b")
        if sort == "real":
            return self.z3.Real(f"{label}_r")
        return self.z3.Int(f"{label}_i")

    @staticmethod
    def _expr_sort_name(value: Any) -> str:
        sort = _z3_sort_of(value)
        if sort is None:
            return "int"
        z3 = z3_module()
        if z3 is not None:
            if sort == z3.BoolSort():
                return "bool"
            if sort == z3.RealSort():
                return "real"
        return "int"

    def _same_expr(self, left: Any, right: Any) -> bool:
        if left is right:
            return True
        try:
            return str(left) == str(right)
        except Exception:
            return False

    @staticmethod
    def _same_constant(left: Any, right: Any) -> bool:
        return type(left) is type(right) and left == right

    def _snapshot_state(self) -> dict[str, Any]:
        return {
            "env": dict(self.env),
            "constants": dict(self.constants),
            "lengths": dict(self.lengths),
            "none_env": dict(self.none_env),
        }

    def _restore_state(self, snapshot: dict[str, Any]) -> None:
        self.env = dict(snapshot["env"])
        self.constants = dict(snapshot["constants"])
        self.lengths = dict(snapshot["lengths"])
        self.none_env = dict(snapshot["none_env"])

    def _merge_states(self, first: dict[str, Any], second: dict[str, Any]) -> None:
        merged_env: dict[str, Any | None] = {}
        keys = set(first["env"]) | set(second["env"])
        for key in keys:
            fallback = self.symbol(key, self.sorts.get(key, "int"))
            left = first["env"].get(key, fallback)
            right = second["env"].get(key, fallback)
            if left is None or right is None:
                merged_env[key] = None
            elif self._same_expr(left, right):
                merged_env[key] = left
            elif self._expr_sort_name(left) != self._expr_sort_name(right):
                # The two branches disagree on the value's theory sort, so no
                # single symbolic term faithfully represents the join.
                merged_env[key] = None
            else:
                merged_env[key] = self.fresh_symbol(key, self._expr_sort_name(left))
        self.env = merged_env
        self.constants = {
            key: value
            for key, value in first["constants"].items()
            if key in second["constants"] and self._same_constant(value, second["constants"][key])
        }
        self.lengths = {
            key: value for key, value in first["lengths"].items() if second["lengths"].get(key) == value
        }
        merged_none: dict[str, Any | None] = {}
        for key in set(first["none_env"]) | set(second["none_env"]):
            left = first["none_env"].get(key)
            right = second["none_env"].get(key)
            if left is not None and right is not None and self._same_expr(left, right):
                merged_none[key] = left
            else:
                # Missing/unknown/differing facts join to "unknown".
                merged_none[key] = None
        self.none_env = merged_none

    def havoc(self, names: Iterable[str]) -> None:
        for name in sorted(set(names)):
            if name in self.env:
                current: Any | None = self.env[name]
            elif name in self.constants:
                current = self.expression(ast.Constant(value=self.constants[name]))
            else:
                current = self.symbol(name, self.sorts.get(name, "int"))
            if current is None:
                # An unencodable binding stays unencodable after the loop.
                self.env[name] = None
            else:
                self.env[name] = self.fresh_symbol(name, self._expr_sort_name(current))
            self.constants.pop(name, None)
            self.lengths.pop(name, None)
            self.none_env[name] = None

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
                if node.id in self.env:
                    return self.env[node.id]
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
                if not _z3_same_sort(left, right):
                    # Integer/real mixes have no single Z3 sort to build the
                    # operator on; leave the site unencodable.
                    return None
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    # Python's ``/`` is true division returning float; only
                    # model it when both operands are already real-sorted.
                    if _z3_is_int(left) or _z3_is_int(right):
                        return None
                    return left / right
                if isinstance(node.op, ast.FloorDiv):
                    # Z3's integer division/modulo use Euclidean semantics,
                    # which differ from Python for negative operands.
                    return None
                if isinstance(node.op, ast.Mod):
                    return None
                if isinstance(node.op, ast.Pow) and (
                    isinstance(node.right, ast.Constant)
                    and isinstance(node.right.value, int)
                    and not isinstance(node.right.value, bool)
                    and 0 <= node.right.value <= 8
                ):
                    if node.right.value == 0:
                        return z3.RealVal(1) if _z3_sort_of(left) == z3.RealSort() else z3.IntVal(1)
                    result = left
                    for _ in range(int(node.right.value) - 1):
                        result = result * left
                    return result
                return None
            if isinstance(node, ast.Compare):
                if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
                    # Identity is only modeled against the ``None`` singleton.
                    comparator = node.comparators[0]
                    if not (isinstance(comparator, ast.Constant) and comparator.value is None):
                        return None
                    none_cond = self._none_status(node.left)
                    if none_cond is None:
                        return None
                    return none_cond if isinstance(node.ops[0], ast.Is) else z3.Not(none_cond)
                left = self.expression(node.left)
                if left is None:
                    return None
                clauses = []
                current = left
                for operator, comparator in zip(node.ops, node.comparators, strict=False):
                    if isinstance(operator, (ast.Is, ast.IsNot, ast.In, ast.NotIn)):
                        return None
                    right = self.expression(comparator)
                    if right is None:
                        return None
                    if not _z3_same_sort(current, right):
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
                if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
                    return None
                name = _expr_text(node.func)
                if name == "len" and len(node.args) == 1:
                    target = node.args[0]
                    if isinstance(target, ast.Name) and target.id in self.lengths:
                        return z3.IntVal(self.lengths[target.id])
                    if isinstance(target, ast.Constant) and isinstance(
                        target.value, (str, bytes, list, tuple)
                    ):
                        return z3.IntVal(len(target.value))
                    return None
                if name == "bool" and len(node.args) == 1:
                    value = self.expression(node.args[0])
                    if value is None:
                        return None
                    return _truthy(value, z3)
                if name in {"int", "abs"} and len(node.args) == 1:
                    value = self.expression(node.args[0])
                    if value is None:
                        return None
                    if not (_z3_is_int(value) or _z3_sort_of(value) == z3.RealSort()):
                        return None
                    if name == "int":
                        # ``int(real)`` truncates toward zero, which the Z3
                        # real theory does not express; only ints pass through.
                        return value if _z3_is_int(value) else None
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
        return _truthy(value, z3)

    def _none_status(self, node: ast.AST | None) -> Any | None:
        """Bool expression for "``node`` evaluates to the None singleton"."""

        if node is None:
            return self.z3.BoolVal(True)
        if isinstance(node, ast.Constant):
            return self.z3.BoolVal(node.value is None)
        if isinstance(node, ast.Name):
            if node.id in self.none_env:
                return self.none_env[node.id]
            if node.id in self.nullable or node.id in self.sorts:
                return self.none_atom(node.id)
            return None
        if isinstance(node, ast.NamedExpr):
            return self._none_status(node.value)
        if isinstance(
            node,
            (
                ast.BinOp,
                ast.UnaryOp,
                ast.Compare,
                ast.List,
                ast.Tuple,
                ast.Set,
                ast.Dict,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
                ast.Lambda,
                ast.JoinedStr,
            ),
        ):
            # Successful evaluation of these produces a non-None object
            # (raises propagate before any assignment takes effect).
            return self.z3.BoolVal(False)
        if isinstance(node, ast.IfExp):
            body = self._none_status(node.body)
            orelse = self._none_status(node.orelse)
            test = self.bool_expression(node.test)
            if body is None or orelse is None or test is None:
                return None
            return self.z3.If(_truthy(test, self.z3), body, orelse)
        return None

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

    def add_unknown_check(
        self,
        kind: str,
        line: int,
        expression: str,
        path_text: Sequence[str],
        reason: str,
    ) -> None:
        """Register a real risk site that V2 cannot encode symbolically.

        Omitting the site would let another encoded site prove the whole
        obligation, so an explicit UNKNOWN residue is recorded instead.
        """

        index = len(self.checks)
        self.checks.append(
            SMTCheck(
                kind=kind,
                line=line,
                expression=expression,
                path=tuple(path_text),
                verdict=Verdict.UNKNOWN,
                reason=reason,
            )
        )
        self._unknown_checks[index] = reason

    def walk(self, statements: Sequence[ast.stmt], path: list[Any], path_text: list[str]) -> None:
        self.depth += 1
        if self.depth > 40:
            # Deeper trees are not traversed; flag so the verifier cannot
            # claim a proof from a partial set of checked sites.
            self.truncated = True
            self.depth -= 1
            return
        for statement in statements:
            # An early return/raise makes the statements after an ``if``
            # reachable only through the other branch.  Capture the condition
            # before walking either branch changes binding/constant state.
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
            if isinstance(statement, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break
        self.depth -= 1

    def _constant_for(self, node: ast.AST | None) -> Any:
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, (bool, int, float)) and not isinstance(value, complex):
                return value
        return _MISSING

    def _set_unknown_name(self, name: str, none_cond: Any | None = None) -> None:
        self.env[name] = None
        self.constants.pop(name, None)
        self.lengths.pop(name, None)
        self.none_env[name] = none_cond

    def _bind_name(
        self,
        name: str,
        term: Any | None,
        none_cond: Any | None,
        length: int | None,
        constant: Any = _MISSING,
    ) -> None:
        self.env[name] = term
        if constant is _MISSING:
            self.constants.pop(name, None)
        else:
            self.constants[name] = constant
        if length is None:
            self.lengths.pop(name, None)
        else:
            self.lengths[name] = length
        self.none_env[name] = none_cond

    def _unbind_target(self, target: ast.AST, path: list[Any], path_text: list[str]) -> None:
        if isinstance(target, ast.Name):
            self._set_unknown_name(target.id, None)
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self._unbind_target(item, path, path_text)
            return
        if isinstance(target, ast.Starred):
            self._unbind_target(target.value, path, path_text)
            return
        if isinstance(target, (ast.Attribute, ast.Subscript)):
            self.eval_with_sites(target, path, path_text)
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                self.constants.pop(target.value.id, None)

    def _assign_target(
        self,
        target: ast.AST,
        value_node: ast.AST,
        term: Any | None,
        none_cond: Any | None,
        length: int | None,
        constant: Any,
        path: list[Any],
        path_text: list[str],
    ) -> None:
        if isinstance(target, ast.Name):
            self._bind_name(target.id, term, none_cond, length, constant)
            return
        # Tuple/list unpacking and attribute/subscript stores are not tracked
        # precisely; drop bindings for any rebound names and still record the
        # risk sites embedded in the targets.
        self._unbind_target(target, path, path_text)

    def _assign_from_value(
        self, target: ast.AST, value_node: ast.AST | None, path: list[Any], path_text: list[str]
    ) -> None:
        if value_node is None:
            return
        self.eval_with_sites(value_node, path, path_text)
        term = self.expression(value_node)
        none_cond = self._none_status(value_node)
        constant = self._constant_for(value_node)
        length = self._literal_length(value_node)
        if length is None and isinstance(value_node, ast.Name):
            length = self.lengths.get(value_node.id)
        self._assign_target(target, value_node, term, none_cond, length, constant, path, path_text)

    def walk_statement(self, statement: ast.stmt, path: list[Any], path_text: list[str]) -> None:
        z3 = self.z3
        if isinstance(statement, ast.Assign):
            self.eval_with_sites(statement.value, path, path_text)
            term = self.expression(statement.value)
            none_cond = self._none_status(statement.value)
            constant = self._constant_for(statement.value)
            length = self._literal_length(statement.value)
            if length is None and isinstance(statement.value, ast.Name):
                length = self.lengths.get(statement.value.id)
            for target in statement.targets:
                self._assign_target(
                    target, statement.value, term, none_cond, length, constant, path, path_text
                )
            return
        if isinstance(statement, ast.AnnAssign):
            if statement.value is not None:
                self._assign_from_value(statement.target, statement.value, path, path_text)
            return
        if isinstance(statement, ast.AugAssign):
            target = statement.target
            if isinstance(target, ast.Name):
                left_node: ast.AST = ast.Name(id=target.id, ctx=ast.Load())
            else:
                self.eval_with_sites(target, path, path_text)
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    self.constants.pop(target.value.id, None)
                left_node = ast.Constant(value=0)
            ast.copy_location(left_node, statement)
            operation = ast.BinOp(left=left_node, op=statement.op, right=statement.value)
            ast.copy_location(operation, statement)
            self.eval_with_sites(operation, path, path_text)
            if isinstance(target, ast.Name):
                term = self.expression(operation)
                self._bind_name(target.id, term, z3.BoolVal(False), None)
            return
        if isinstance(statement, ast.Expr):
            self.eval_with_sites(statement.value, path, path_text)
            return
        if isinstance(statement, ast.Return):
            self.eval_with_sites(statement.value, path, path_text)
            return
        if isinstance(statement, ast.Raise):
            self.eval_with_sites(statement.exc, path, path_text)
            self.eval_with_sites(statement.cause, path, path_text)
            return
        if isinstance(statement, ast.Assert):
            self.eval_with_sites(statement.test, path, path_text)
            self.eval_with_sites(statement.msg, path, path_text)
            test = self.bool_expression(statement.test)
            if test is not None:
                path.append(_truthy(test, z3))
                path_text.append(_expr_text(statement.test))
            return
        if isinstance(statement, ast.If):
            self.eval_with_sites(statement.test, path, path_text)
            test = self.bool_expression(statement.test)
            snapshot = self._snapshot_state()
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
            self.walk(statement.body, then_path, then_text)
            then_state = self._snapshot_state()
            self._restore_state(snapshot)
            self.walk(statement.orelse, else_path, else_text)
            else_state = self._snapshot_state()
            body_exit = _block_terminates(statement.body)
            else_exit = _block_terminates(statement.orelse)
            if body_exit and else_exit:
                self._restore_state(snapshot)
            elif body_exit:
                self._restore_state(else_state)
            elif else_exit:
                self._restore_state(then_state)
            else:
                self._merge_states(then_state, else_state)
            return
        if isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            assigned = _collect_assigned_names([statement])
            test = None
            if isinstance(statement, ast.While):
                self.eval_with_sites(statement.test, path, path_text)
                test = self.bool_expression(statement.test)
            else:
                self.eval_with_sites(statement.iter, path, path_text)
                if isinstance(statement.target, ast.Name):
                    assigned.add(statement.target.id)
            self.havoc(assigned)
            loop_state = self._snapshot_state()
            if isinstance(statement, ast.While):
                # The test is re-evaluated on every iteration with loop-carried
                # values; register its risk sites again with those names havocked.
                self.eval_with_sites(statement.test, list(path), list(path_text))
            body_path = list(path)
            body_text = list(path_text)
            if isinstance(statement, ast.While) and test is not None:
                body_path.append(_truthy(test, z3))
                body_text.append(_expr_text(statement.test))
            self.walk(statement.body, body_path, body_text)
            self._restore_state(loop_state)
            self.walk(statement.orelse, list(path), list(path_text))
            self._restore_state(loop_state)
            return
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            assigned = _collect_assigned_names([statement])
            for item in statement.items:
                self.eval_with_sites(item.context_expr, path, path_text)
                if item.optional_vars is not None:
                    self._unbind_target(item.optional_vars, path, path_text)
            snapshot = self._snapshot_state()
            self.walk(statement.body, list(path), list(path_text))
            # ``__exit__`` may suppress an exception raised part-way through the
            # body, so post-body bindings are not guaranteed.
            self._restore_state(snapshot)
            self.havoc(assigned)
            return
        if isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
            pre = self._snapshot_state()
            assigned_body = _collect_assigned_names(statement.body)
            assigned_all = _collect_assigned_names([statement])
            self.walk(statement.body, list(path), list(path_text))
            body_state = self._snapshot_state()
            self._restore_state(body_state)
            if statement.orelse:
                self.walk(statement.orelse, list(path), list(path_text))
            for handler in statement.handlers:
                # A handler can be entered after any prefix of the body ran.
                self._restore_state(pre)
                self.havoc(assigned_body)
                if handler.type is not None:
                    self.eval_with_sites(handler.type, path, path_text)
                if handler.name:
                    self._set_unknown_name(handler.name, None)
                self.walk(handler.body, list(path), list(path_text))
            self._restore_state(pre)
            self.havoc(assigned_all)
            if statement.finalbody:
                self.walk(statement.finalbody, list(path), list(path_text))
            return
        if isinstance(statement, ast.Match):
            self.eval_with_sites(statement.subject, path, path_text)
            pre = self._snapshot_state()
            assigned = _collect_assigned_names([statement])
            for case in statement.cases:
                self._restore_state(pre)
                capture_names: set[str] = set()
                for pattern_item in ast.walk(case.pattern):
                    if isinstance(pattern_item, (ast.MatchAs, ast.MatchStar)) and pattern_item.name:
                        capture_names.add(pattern_item.name)
                    elif isinstance(pattern_item, ast.MatchMapping) and pattern_item.rest:
                        capture_names.add(pattern_item.rest)
                for name in capture_names:
                    self._set_unknown_name(name, None)
                case_path = list(path)
                case_text = list(path_text)
                if case.guard is not None:
                    self.eval_with_sites(case.guard, path, path_text)
                    guard = self.bool_expression(case.guard)
                    if guard is not None:
                        case_path.append(_truthy(guard, z3))
                        case_text.append(_expr_text(case.guard))
                self.walk(case.body, case_path, case_text)
            self._restore_state(pre)
            self.havoc(assigned)
            return
        if isinstance(statement, ast.Delete):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    self._set_unknown_name(target.id, None)
                else:
                    self._unbind_target(target, path, path_text)
            return
        if isinstance(statement, (ast.Global, ast.Nonlocal)):
            for name in statement.names:
                self._set_unknown_name(name, None)
            return
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for decorator in getattr(statement, "decorator_list", ()):
                self.eval_with_sites(decorator, path, path_text)
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in (*statement.args.defaults, *statement.args.kw_defaults):
                    if default is not None:
                        self.eval_with_sites(default, path, path_text)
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

    def _tracks_none(self, name: str) -> bool:
        return name in self.nullable or name in self.none_env

    def _add_none_deref_check(
        self,
        base: ast.AST,
        line: int,
        expression: str,
        path: list[Any],
        path_text: list[str],
        *,
        force_unknown: bool,
    ) -> None:
        if force_unknown:
            self.add_unknown_check(
                ObligationKind.NONE_DEREF.value,
                line,
                expression,
                path_text,
                "nullability inside nested scope or assignment expression",
            )
            return
        condition = self._none_status(base)
        if condition is None:
            self.add_unknown_check(
                ObligationKind.NONE_DEREF.value,
                line,
                expression,
                path_text,
                "nullability is not SMT-encodable",
            )
            return
        if isinstance(base, ast.Name) and not self._tracks_none(base.id):
            return
        self.add_check(ObligationKind.NONE_DEREF.value, line, expression, condition, path, path_text)

    def eval_with_sites(self, node: ast.AST | None, path: list[Any], path_text: list[str]) -> None:
        """Evaluate an expression and register every embedded risk site."""

        if node is None:
            return
        z3 = self.z3
        nodes = list(ast.walk(node))
        unsafe_state = any(
            isinstance(
                item,
                (
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                    ast.NamedExpr,
                ),
            )
            for item in nodes
        )
        for child in nodes:
            line = int(getattr(child, "lineno", 0) or 0)
            if isinstance(child, ast.BinOp) and isinstance(child.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                expression_text = f"{_expr_text(child.left)} / {_expr_text(child.right)}"
                if unsafe_state:
                    self.add_unknown_check(
                        ObligationKind.DIV_BY_ZERO.value,
                        line,
                        expression_text,
                        path_text,
                        "division in expression with nested scope or assignment expression",
                    )
                    continue
                divisor = self.expression(child.right)
                if divisor is None or not (_z3_is_int(divisor) or _z3_sort_of(divisor) == z3.RealSort()):
                    self.add_unknown_check(
                        ObligationKind.DIV_BY_ZERO.value,
                        line,
                        expression_text,
                        path_text,
                        "divisor is not SMT-encodable",
                    )
                    continue
                zero = z3.IntVal(0) if _z3_is_int(divisor) else z3.RealVal(0)
                self.add_check(
                    ObligationKind.DIV_BY_ZERO.value,
                    line,
                    expression_text,
                    divisor == zero,
                    path,
                    path_text,
                )
            elif isinstance(child, ast.BinOp) and isinstance(child.op, ast.Pow):
                right = child.right
                safe_exponent = (
                    isinstance(right, ast.Constant)
                    and isinstance(right.value, int)
                    and not isinstance(right.value, bool)
                    and right.value >= 0
                )
                if not safe_exponent:
                    self.add_unknown_check(
                        ObligationKind.DIV_BY_ZERO.value,
                        line,
                        _expr_text(child),
                        path_text,
                        "power operation may have a negative exponent",
                    )
            elif isinstance(child, ast.Subscript):
                expression_text = _expr_text(child)
                if not isinstance(child.slice, ast.Slice):
                    if unsafe_state:
                        self.add_unknown_check(
                            ObligationKind.INDEX_BOUNDS.value,
                            line,
                            expression_text,
                            path_text,
                            "subscript index in expression with nested scope or assignment expression",
                        )
                    else:
                        index = self.expression(child.slice)
                        length = self._subscript_length(child.value)
                        if index is None or not _z3_is_int(index):
                            self.add_unknown_check(
                                ObligationKind.INDEX_BOUNDS.value,
                                line,
                                expression_text,
                                path_text,
                                "symbolic index is not SMT-encodable",
                            )
                        elif length is None:
                            self.add_unknown_check(
                                ObligationKind.INDEX_BOUNDS.value,
                                line,
                                expression_text,
                                path_text,
                                "sequence length is not known to V2",
                            )
                        else:
                            length_term = z3.IntVal(length)
                            self.add_check(
                                ObligationKind.INDEX_BOUNDS.value,
                                line,
                                expression_text,
                                z3.Or(index < -length_term, index >= length_term),
                                path,
                                path_text,
                            )
                base = child.value
                if isinstance(base, ast.Name):
                    if self._tracks_none(base.id):
                        self._add_none_deref_check(
                            base,
                            line,
                            expression_text,
                            path,
                            path_text,
                            force_unknown=unsafe_state,
                        )
                elif isinstance(base, (ast.Attribute, ast.Call, ast.Subscript, ast.IfExp, ast.BoolOp)):
                    self._add_none_deref_check(
                        base,
                        line,
                        expression_text,
                        path,
                        path_text,
                        force_unknown=unsafe_state,
                    )
            elif isinstance(child, ast.Attribute):
                base = child.value
                expression_text = _expr_text(child)
                if isinstance(base, ast.Name):
                    if self._tracks_none(base.id):
                        self._add_none_deref_check(
                            base,
                            line,
                            expression_text,
                            path,
                            path_text,
                            force_unknown=unsafe_state,
                        )
                elif isinstance(base, (ast.Attribute, ast.Call, ast.Subscript, ast.IfExp, ast.BoolOp)):
                    self._add_none_deref_check(
                        base,
                        line,
                        expression_text,
                        path,
                        path_text,
                        force_unknown=unsafe_state,
                    )
            elif isinstance(child, ast.Call):
                base = child.func
                if isinstance(base, ast.Name) and self._tracks_none(base.id):
                    self._add_none_deref_check(
                        base,
                        line,
                        _expr_text(child),
                        path,
                        path_text,
                        force_unknown=unsafe_state,
                    )
        # Walrus assignments mutate state; their RHS was handled above (as an
        # unencodable expression), and the target binding is now unknown.
        for child in nodes:
            if isinstance(child, ast.NamedExpr) and isinstance(child.target, ast.Name):
                self._set_unknown_name(child.target.id, None)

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
                reason=resolved.get(index, (Verdict.UNKNOWN, "", ""))[1]
                or encoder._unknown_checks.get(index, ""),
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
            if encoder.truncated:
                refined.append(
                    obligation.with_status(
                        Verdict.UNKNOWN,
                        validator="V2",
                        detail="function nesting exceeds SMT traversal depth",
                    )
                )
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
