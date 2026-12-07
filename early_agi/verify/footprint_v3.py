"""V3 effect/data footprint verification.

V3 answers the question V0 cannot: *which externally visible effects and which
parameter-derived values does this changed function actually touch?*  It builds
an interprocedural read/write/effect footprint for the candidate, follows local
helper calls (bounded), and checks the declared :class:`SpecContract` footprint.

The analyzer is deliberately conservative.  An external call it cannot classify
makes the forbidden-effect obligation ``UNKNOWN`` rather than a false ``PROVED``;
a forbidden effect is a hard ``REFUTED``.  Local helpers are resolved from the
module so ordinary internal calls can still be proved.
"""

from __future__ import annotations

import ast
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .certificate import Obligation, ObligationKind, Verdict
from .delta_ir import FunctionSlice
from .obligations import FORBIDDEN_EFFECTS, SpecContract, classify_effects

__all__ = [
    "Footprint",
    "FootprintAnalyzer",
    "FootprintResult",
    "PartitionDisjointness",
    "analyze_footprint",
    "footprint_of",
    "verify_disjoint_footprints",
]

_PURE_BUILTINS = frozenset(
    {
        "abs",
        "all",
        "any",
        "ascii",
        "bin",
        "bool",
        "bytearray",
        "bytes",
        "callable",
        "chr",
        "complex",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "getattr",
        "hasattr",
        "hash",
        "hex",
        "id",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "oct",
        "ord",
        "pow",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "type",
        "zip",
    }
)
_PURE_PREFIXES = (
    "math.",
    "cmath.",
    "json.",
    "re.",
    "hashlib.",
    "hmac.",
    "base64.",
    "binascii.",
    "itertools.",
    "functools.",
    "collections.",
    "operator.",
    "typing.",
    "dataclasses.",
    "enum.",
    "decimal.",
    "fractions.",
    "statistics.",
    "string.",
    "textwrap.",
    "struct.",
    "uuid.",
    "time.monotonic",
    "time.perf_counter",
    "time.time",
)
_KNOWN_EFFECTFUL = frozenset(
    {
        "open",
        "print",
        "input",
        "os.remove",
        "os.unlink",
        "os.rename",
        "os.mkdir",
        "os.makedirs",
        "shutil.copy",
        "shutil.copyfile",
        "shutil.move",
        "shutil.rmtree",
        "subprocess.run",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.Popen",
        "socket.socket",
        "socket.create_connection",
    }
)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in sorted(value, key=repr))
    return value


def _dotted(node: ast.AST | None) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        root = _dotted(node.value)
        return f"{root}.{node.attr}" if root else node.attr
    if isinstance(node, ast.Subscript):
        return _dotted(node.value)
    if isinstance(node, ast.Starred):
        return _dotted(node.value)
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    return ""


def _const_truth(node: ast.AST | None) -> bool | None:
    if isinstance(node, ast.Constant):
        if node.value is None:
            return False
        if isinstance(node.value, (bool, int, float, str, bytes)):
            return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = _const_truth(node.operand)
        return None if value is None else not value
    return None


@dataclass(frozen=True)
class Footprint:
    reads: frozenset[str] = frozenset()
    writes: frozenset[str] = frozenset()
    effects: frozenset[str] = frozenset()
    calls: frozenset[str] = frozenset()
    params: tuple[str, ...] = ()
    used_params: frozenset[str] = frozenset()
    returns: tuple[str, ...] = ()
    unknown_calls: frozenset[str] = frozenset()
    loops: bool = False
    recursive: bool = False

    @property
    def unused_params(self) -> tuple[str, ...]:
        return tuple(name for name in self.params if name not in self.used_params)

    @property
    def has_external_effects(self) -> bool:
        return bool(self.effects)

    @property
    def unknown_effect_risk(self) -> bool:
        return bool(self.unknown_calls)

    def merge(self, other: Footprint) -> Footprint:
        return Footprint(
            reads=self.reads | other.reads,
            writes=self.writes | other.writes,
            effects=self.effects | other.effects,
            calls=self.calls | other.calls,
            params=self.params if self.params else other.params,
            used_params=self.used_params | other.used_params,
            returns=self.returns + other.returns,
            unknown_calls=self.unknown_calls | other.unknown_calls,
            loops=self.loops or other.loops,
            recursive=self.recursive or other.recursive,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "reads": sorted(self.reads),
            "writes": sorted(self.writes),
            "effects": sorted(self.effects),
            "calls": sorted(self.calls),
            "params": list(self.params),
            "used_params": sorted(self.used_params),
            "unused_params": list(self.unused_params),
            "returns": list(self.returns),
            "unknown_calls": sorted(self.unknown_calls),
            "loops": self.loops,
            "recursive": self.recursive,
        }


@dataclass(frozen=True)
class FootprintResult:
    footprint: Footprint = field(default_factory=Footprint)
    before: Footprint | None = None
    obligations: tuple[Obligation, ...] = ()
    elapsed_ms: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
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
            "footprint": self.footprint.as_dict(),
            "before": self.before.as_dict() if self.before else None,
            "obligations": [item.as_dict() for item in self.obligations],
            "elapsed_ms": self.elapsed_ms,
            "metadata": dict(self.metadata),
        }


class _Builder:
    def __init__(
        self,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        module_functions: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
        *,
        depth: int = 0,
        memo: dict[str, Footprint] | None = None,
        stack: tuple[str, ...] = (),
        assume_pure: frozenset[str] = frozenset(),
    ) -> None:
        self.function = function
        self.module_functions = module_functions
        self.depth = depth
        self.memo = memo if memo is not None else {}
        self.stack = stack
        self.assume_pure = assume_pure
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.effects: set[str] = set()
        self.calls: set[str] = set()
        self.unknown_calls: set[str] = set()
        self.used_params: set[str] = set()
        self.returns: list[str] = []
        self.params = tuple(
            argument.arg
            for argument in [
                *function.args.posonlyargs,
                *function.args.args,
                *function.args.kwonlyargs,
            ]
        )
        self.aliases: dict[str, str] = {}
        self.derived: dict[str, set[str]] = {}
        self.globals: set[str] = set()
        self.loops = False
        self.recursive = False

    # -- names -----------------------------------------------------------
    def _canonical(self, name: str) -> str:
        seen: set[str] = set()
        while name in self.aliases and name not in seen:
            seen.add(name)
            name = self.aliases[name]
        return name

    def _param_root(self, name: str) -> str | None:
        canonical = self._canonical(name)
        root = canonical.split(".", 1)[0]
        if root in self.params:
            return root
        for param in self.derived.get(name, ()):
            if param in self.params:
                return param
        return None

    def read(self, node: ast.AST | None) -> set[str]:
        if node is None:
            return set()
        found: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                canonical = self._canonical(child.id)
                found.add(canonical)
                root = self._param_root(child.id)
                if root:
                    self.used_params.add(root)
                for param in self.derived.get(child.id, ()):
                    self.used_params.add(param)
            elif isinstance(child, ast.Attribute) and isinstance(child.ctx, ast.Load):
                found.add(self._canonical(_dotted(child)))
        self.reads.update(found)
        return found

    def expression(self, node: ast.AST | None) -> set[str]:
        """Read names and resolve every call nested anywhere in an expression."""

        if node is None:
            return set()
        found = self.read(node)
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                self.call(child)
        return found

    def write(self, target: ast.AST, value: ast.AST | None = None) -> None:
        if isinstance(target, ast.Name):
            name = target.id
            if name in self.globals:
                self.writes.add(name)
            derived: set[str] = set()
            if value is not None:
                for child in ast.walk(value):
                    if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                        root = self._param_root(child.id)
                        if root:
                            derived.add(root)
                        derived.update(self.derived.get(child.id, ()))
                canonical = (
                    self._canonical(_dotted(value)) if isinstance(value, (ast.Name, ast.Attribute)) else ""
                )
            else:
                canonical = ""
            if canonical and canonical != name:
                self.aliases[name] = canonical
            else:
                self.aliases.pop(name, None)
            self.derived[name] = derived
            return
        dotted = self._canonical(_dotted(target))
        if dotted:
            self.writes.add(dotted)
            root = dotted.split(".", 1)[0]
            if root in self.params:
                self.used_params.add(root)
        if isinstance(target, ast.Subscript):
            self.read(target.value)
            self.read(target.slice)

    def metrics(self) -> Footprint:
        return Footprint(
            reads=frozenset(self.reads),
            writes=frozenset(self.writes),
            effects=frozenset(self.effects),
            calls=frozenset(self.calls),
            params=self.params,
            used_params=frozenset(self.used_params),
            returns=tuple(self.returns),
            unknown_calls=frozenset(self.unknown_calls),
            loops=self.loops,
            recursive=self.recursive,
        )

    # -- effects ---------------------------------------------------------
    def call(self, node: ast.Call) -> None:
        name = _dotted(node.func)
        self.calls.add(name)
        for argument in [*node.args, *(keyword.value for keyword in node.keywords)]:
            self.read(argument)
        self.read(node.func)
        effects = set(classify_effects(node))
        if not effects:
            if name == "print":
                effects.add("io.write")
            elif name == "input":
                effects.add("io.read")
            elif name.startswith("logging."):
                effects.add("log.write")
        self.effects.update(effects)
        if isinstance(node.func, ast.Name) and node.func.id in self.module_functions:
            callee_name = node.func.id
            if callee_name in self.stack:
                self.recursive = True
                return
            if self.depth >= 8:
                self.unknown_calls.add(callee_name)
                return
            callee = self.module_functions[callee_name]
            key = callee_name
            if key in self.memo:
                merged = self.memo[key]
            else:
                child = _Builder(
                    callee,
                    self.module_functions,
                    depth=self.depth + 1,
                    memo=self.memo,
                    stack=(*self.stack, callee_name),
                    assume_pure=self.assume_pure,
                )
                child.walk(callee.body)
                merged = child.metrics()
                self.memo[key] = merged
            # Parameters of the callee are bound by the caller, so only merge
            # the callee's global/attribute reads and observable effects.
            self.reads.update(item for item in merged.reads if "." in item)
            self.writes.update(merged.writes)
            self.effects.update(merged.effects)
            self.unknown_calls.update(merged.unknown_calls)
            self.calls.update(merged.calls)
            return
        if not effects and not self._known_pure(name):
            self.unknown_calls.add(name)

    def _known_pure(self, name: str) -> bool:
        if not name:
            return True
        short = name.rsplit(".", 1)[-1]
        if name in self.assume_pure or short in self.assume_pure:
            return True
        if name in _KNOWN_EFFECTFUL or short in _KNOWN_EFFECTFUL:
            return False
        if name in _PURE_BUILTINS or short in _PURE_BUILTINS:
            return True
        return name.startswith(_PURE_PREFIXES)

    # -- statements ------------------------------------------------------
    def walk(self, statements: Sequence[ast.stmt]) -> None:
        for statement in statements:
            self.statement(statement)

    def statement(self, statement: ast.stmt) -> None:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(statement, ast.Assign):
            self.expression(statement.value)
            for target in statement.targets:
                self.write(target, statement.value)
            return
        if isinstance(statement, ast.AnnAssign):
            if statement.value is not None:
                self.expression(statement.value)
                self.write(statement.target, statement.value)
            return
        if isinstance(statement, ast.AugAssign):
            self.expression(statement.target)
            self.expression(statement.value)
            self.write(statement.target, statement.value)
            return
        if isinstance(statement, ast.Expr):
            self.expression(statement.value)
            return
        if isinstance(statement, ast.Return):
            self.expression(statement.value)
            self.returns.append(_source_text(statement.value))
            return
        if isinstance(statement, ast.Raise):
            self.expression(statement.exc)
            return
        if isinstance(statement, ast.Assert):
            self.expression(statement.test)
            self.expression(statement.msg)
            return
        if isinstance(statement, ast.If):
            self.expression(statement.test)
            truth = _const_truth(statement.test)
            if truth is True:
                self.walk(statement.body)
            elif truth is False:
                self.walk(statement.orelse)
            else:
                self.walk(statement.body)
                self.walk(statement.orelse)
            return
        if isinstance(statement, (ast.For, ast.AsyncFor)):
            self.loops = True
            self.expression(statement.iter)
            self.write(statement.target)
            self.walk(statement.body)
            self.walk(statement.orelse)
            return
        if isinstance(statement, ast.While):
            self.loops = True
            self.expression(statement.test)
            truth = _const_truth(statement.test)
            if truth is not False:
                self.walk(statement.body)
            self.walk(statement.orelse)
            return
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                self.expression(item.context_expr)
                if item.optional_vars is not None:
                    self.write(item.optional_vars)
            self.walk(statement.body)
            return
        if isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
            self.walk(statement.body)
            for handler in statement.handlers:
                self.expression(handler.type)
                if handler.name:
                    self.write(ast.Name(id=handler.name, ctx=ast.Store()))
                self.walk(handler.body)
            self.walk(statement.orelse)
            self.walk(statement.finalbody)
            return
        if isinstance(statement, ast.Match):
            self.expression(statement.subject)
            for case in statement.cases:
                if case.guard is not None:
                    self.expression(case.guard)
                self.walk(case.body)
            return
        if isinstance(statement, (ast.Global, ast.Nonlocal)):
            self.globals.update(statement.names)
            return
        if isinstance(statement, (ast.Break, ast.Continue, ast.Pass)):
            return
        for child in ast.iter_child_nodes(statement):
            if isinstance(child, ast.expr):
                self.expression(child)


def _source_text(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _module_functions(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _resolve(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    source: str | None,
    module_source: str | None,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, str]:
    if isinstance(function, FunctionSlice):
        function_source = source or function.after_source or function.before_source
        module_text = module_source or function_source
        tree = ast.parse(function_source)
        candidates = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function.name
        ]
        if not candidates:
            raise ValueError("delta slice contains no function body")
        return candidates[0], function_source, module_text
    if isinstance(function, str):
        text = function
        tree = ast.parse(text)
        node = next(
            (item for item in ast.walk(tree) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))),
            None,
        )
        if node is None:
            raise ValueError("source contains no function")
        return node, text, module_source or text
    return function, source or ast.unparse(function), module_source or source or ast.unparse(function)


class FootprintAnalyzer:
    """Compute and check V3 footprints."""

    def __init__(
        self,
        *,
        assume_pure: Iterable[str] = (),
        forbidden_effects: Iterable[str] = FORBIDDEN_EFFECTS,
    ) -> None:
        self.assume_pure = frozenset(assume_pure)
        self.forbidden_effects = frozenset(forbidden_effects)

    def footprint(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        *,
        source: str | None = None,
        module_source: str | None = None,
    ) -> Footprint:
        node, _function_source, module_text = _resolve(function, source, module_source)
        tree = ast.parse(module_text)
        module_functions = _module_functions(tree)
        builder = _Builder(
            node,
            module_functions,
            assume_pure=self.assume_pure,
        )
        builder.walk(node.body)
        return builder.metrics()

    def check(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        *,
        source: str | None = None,
        module_source: str | None = None,
        spec: SpecContract | None = None,
        required_params: Iterable[str] = (),
        before: Footprint | None = None,
        subject: str = "",
    ) -> FootprintResult:
        started = time.perf_counter()
        node, function_source, module_text = _resolve(function, source, module_source)
        footprint = self.footprint(function, source=function_source, module_source=module_text)
        allowed = spec.allowed_effects if spec is not None else None
        forbidden = set(self.forbidden_effects)
        if spec is not None:
            forbidden |= set(spec.forbidden_effects)
            required = tuple(required_params) or spec.params_for("", node.name)
        else:
            required = tuple(required_params)
        obligations: list[Obligation] = []
        effects = set(footprint.effects)
        bad = effects & forbidden
        outside = set() if allowed is None else effects - set(allowed)
        unknown = set(footprint.unknown_calls)
        if bad:
            status = Verdict.REFUTED
            detail = f"forbidden effects: {sorted(bad)}"
        elif outside:
            status = Verdict.REFUTED
            detail = f"effects outside declared footprint: {sorted(outside)}"
        elif unknown:
            status = Verdict.UNKNOWN
            detail = f"unclassified external calls may have effects: {sorted(unknown)}"
        else:
            status = Verdict.PROVED
            detail = "effect footprint is within the declared/forbidden set"
        obligations.append(
            Obligation(
                kind=ObligationKind.FORBIDDEN_EFFECT.value,
                status=status,
                subject=subject or node.name,
                detail=detail,
                validator="V3",
                evidence=tuple(sorted(effects)) + tuple(f"calls:{name}" for name in sorted(unknown)),
            )
        )
        if required:
            unused = tuple(name for name in required if name not in footprint.used_params)
            obligations.append(
                Obligation(
                    kind="spec_param_unused",
                    status=Verdict.REFUTED if unused else Verdict.PROVED,
                    subject=subject or node.name,
                    detail=(
                        "spec-required parameters have no observable data dependence: " + ", ".join(unused)
                        if unused
                        else "all spec-required parameters influence reachable code"
                    ),
                    validator="V3",
                    evidence=unused,
                )
            )
        if before is not None:
            new_effects = effects - set(before.effects)
            if new_effects and not bad and not outside:
                obligations.append(
                    Obligation(
                        kind="v3_footprint_delta",
                        status=Verdict.UNKNOWN,
                        subject=subject or node.name,
                        detail=f"new effects introduced by patch: {sorted(new_effects)}",
                        validator="V3",
                    )
                )
        elapsed = (time.perf_counter() - started) * 1000.0
        return FootprintResult(
            footprint=footprint,
            before=before,
            obligations=tuple(obligations),
            elapsed_ms=elapsed,
            metadata={
                "subject": subject or node.name,
                "allowed_effects": None if allowed is None else sorted(allowed),
                "forbidden_effects": sorted(forbidden),
                "required_params": list(required),
            },
        )

    def __call__(self, *args: Any, **kwargs: Any) -> FootprintResult:
        return self.check(*args, **kwargs)


def analyze_footprint(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    *,
    source: str | None = None,
    module_source: str | None = None,
    spec: SpecContract | None = None,
    required_params: Iterable[str] = (),
    before: Footprint | None = None,
    assume_pure: Iterable[str] = (),
    subject: str = "",
) -> FootprintResult:
    return FootprintAnalyzer(assume_pure=assume_pure).check(
        function,
        source=source,
        module_source=module_source,
        spec=spec,
        required_params=required_params,
        before=before,
        subject=subject,
    )


def footprint_of(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    *,
    source: str | None = None,
    module_source: str | None = None,
    assume_pure: Iterable[str] = (),
) -> Footprint:
    return FootprintAnalyzer(assume_pure=assume_pure).footprint(
        function, source=source, module_source=module_source
    )


# ---------------------------------------------------------------------------
# Cross-partition disjointness (Pillar 2)
# ---------------------------------------------------------------------------

_READ_ONLY_EFFECTS = frozenset({"fs.read", "io.read", "net.read"})


@dataclass(frozen=True)
class PartitionDisjointness:
    """Conservative DISJOINT/COUPLED verdict for two execution partitions."""

    status: str
    conflicts: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    boundary_symbols: frozenset[str] = frozenset()
    footprints: tuple[Footprint, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in {"DISJOINT", "COUPLED"}:
            raise ValueError("partition status must be DISJOINT or COUPLED")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def disjoint(self) -> bool:
        return self.status == "DISJOINT"

    @property
    def serialized(self) -> bool:
        return not self.disjoint

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "disjoint": self.disjoint,
            "serialized": self.serialized,
            "conflicts": list(self.conflicts),
            "unknown": list(self.unknown),
            "boundary_symbols": sorted(self.boundary_symbols),
            "footprints": [item.as_dict() for item in self.footprints],
            "metadata": dict(self.metadata),
        }


def _merge_callee(caller: Footprint, callee: Footprint) -> Footprint:
    return caller.merge(
        Footprint(
            reads=frozenset(item for item in callee.reads if "." in item),
            writes=callee.writes,
            effects=callee.effects,
            calls=callee.calls,
            unknown_calls=callee.unknown_calls,
            loops=callee.loops,
            recursive=callee.recursive,
        )
    )


def _relative_module(path: str, module: str | None, level: int) -> str:
    parts = path.replace("\\", "/").split("/")[:-1]
    if level > 0:
        parents = level - 1
        if parents > len(parts):
            return ""
        parts = parts[: len(parts) - parents]
    if module:
        parts.extend(module.split("."))
    return "/".join(parts) + ".py"


def _import_targets(tree: ast.Module, path: str, sources: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    """Map imported call prefixes to (module path, symbol) in this source set."""

    targets: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            base = _relative_module(path, node.module, node.level)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                module_file = "/".join([*base.rsplit(".py", 1)[0].split("/"), alias.name]) + ".py"
                if module_file in sources:
                    targets[local + "."] = (module_file, "")
                else:
                    targets[local] = (base, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module_path = alias.name.replace(".", "/") + ".py"
                if module_path not in sources:
                    continue
                targets[alias.name + "."] = (module_path, "")
                if alias.asname:
                    targets[alias.asname + "."] = (module_path, "")
    return targets


def _resolve_cross_call(
    path: str,
    call: str,
    imports: Mapping[str, tuple[str, str]],
    functions: Mapping[tuple[str, str], Footprint],
) -> tuple[str, str] | None:
    for prefix, (module, symbol) in sorted(imports.items(), key=lambda item: -len(item[0])):
        if prefix.endswith(".") and call.startswith(prefix):
            candidate = (module, call[len(prefix) :].split(".", 1)[0])
            if candidate in functions:
                return candidate
        elif call == prefix and (module, symbol) in functions:
            return module, symbol
    _ = path
    return None


def _sources_footprint(
    sources: Mapping[str, str],
    analyzer: FootprintAnalyzer,
    resolver_sources: Mapping[str, str] | None = None,
) -> Footprint:
    """Analyze owned modules with a shared cross-file resolver context."""

    normalized = {str(path).replace("\\", "/"): str(source) for path, source in sources.items()}
    resolution = dict(normalized)
    if resolver_sources is not None:
        resolution.update(
            {str(path).replace("\\", "/"): str(source) for path, source in resolver_sources.items()}
        )
    raw_functions: dict[tuple[str, str], Footprint] = {}
    imports: dict[str, dict[str, tuple[str, str]]] = {}
    module_level: dict[str, Footprint] = {}
    for path, source in sorted(resolution.items()):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            module_level[path] = Footprint(unknown_calls=frozenset({f"syntax_error:{path}"}))
            continue
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        imports[path] = _import_targets(tree, path, resolution)
        if path in normalized:
            synthetic = ast.parse("def __partition_module__():\n    pass\n").body[0]
            builder = _Builder(synthetic, _module_functions(tree), assume_pure=analyzer.assume_pure)
            builder.walk(tree.body)
            module_level[path] = builder.metrics()
        for node in nodes:
            raw_functions[(path, node.name)] = analyzer.footprint(
                node,
                source=ast.unparse(node),
                module_source=source,
            )
    memo: dict[tuple[str, str], Footprint] = {}

    def compose(key: tuple[str, str], stack: tuple[tuple[str, str], ...]) -> Footprint:
        if key in memo:
            return memo[key]
        if key in stack or len(stack) >= 8:
            return Footprint(unknown_calls=frozenset({f"recursive:{key[1]}"}))
        path, _name = key
        footprint = raw_functions[key]
        unknown: set[str] = set(footprint.unknown_calls)
        resolved: set[str] = set()
        for call in sorted(tuple(unknown)):
            target = _resolve_cross_call(path, call, imports.get(path, {}), raw_functions)
            if target is None or target in stack:
                continue
            unknown.discard(call)
            resolved.add(call)
            footprint = _merge_callee(footprint, compose(target, (*stack, key)))
        unknown.update(footprint.unknown_calls)
        unknown.difference_update(resolved)
        footprint = Footprint(
            reads=footprint.reads,
            writes=footprint.writes,
            effects=footprint.effects,
            calls=footprint.calls,
            params=footprint.params,
            used_params=footprint.used_params,
            returns=footprint.returns,
            unknown_calls=frozenset(unknown),
            loops=footprint.loops,
            recursive=footprint.recursive,
        )
        memo[key] = footprint
        return footprint

    result = Footprint()
    for path in sorted(normalized):
        result = result.merge(module_level.get(path, Footprint()))
    for key in sorted(raw_functions):
        if key[0] in normalized:
            result = result.merge(compose(key, ()))
    return result


def _coerce_partition(
    value: Any,
    analyzer: FootprintAnalyzer,
    root: str | None,
    resolver_sources: Mapping[str, str] | None = None,
) -> Footprint:
    if isinstance(value, Footprint):
        return value
    if isinstance(value, Mapping):
        nested = value.get("footprint")
        if isinstance(nested, Footprint):
            base = nested
        elif nested is not None:
            base = _coerce_partition(nested, analyzer, root, resolver_sources)
        else:
            base = Footprint()
        sources = value.get("sources")
        if sources is None and value.get("files") is not None:
            files = value["files"]
            if isinstance(files, Mapping):
                sources = files
            elif root is not None:
                from pathlib import Path

                sources = {}
                for path in files:
                    try:
                        sources[str(path)] = (Path(root) / str(path)).read_text(encoding="utf-8")
                    except OSError:
                        sources[str(path)] = "def __unreadable__():\n    unknown_call()\n"
        if sources is not None:
            base = base.merge(_sources_footprint(dict(sources), analyzer, resolver_sources))
        unknown = set(base.unknown_calls)
        unknown.update(str(item) for item in value.get("unanalyzed_calls", ()))
        escaped = frozenset(str(item) for item in value.get("escaped_mutables", ()))
        global_writes = frozenset(str(item) for item in value.get("global_writes", ()))
        unknown.update(f"escaped:{item}" for item in escaped)
        unknown.update(f"global:{item}" for item in global_writes)
        return Footprint(
            reads=base.reads | frozenset(str(item) for item in value.get("reads", ())),
            writes=base.writes | global_writes | frozenset(str(item) for item in value.get("writes", ())),
            effects=base.effects | frozenset(str(item) for item in value.get("effects", ())),
            calls=base.calls,
            params=base.params,
            used_params=base.used_params,
            returns=base.returns,
            unknown_calls=frozenset(unknown),
            loops=base.loops,
            recursive=base.recursive,
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and root is not None:
        return _coerce_partition({"files": value}, analyzer, root, resolver_sources)
    raise TypeError("each partition must be a Footprint, mapping, or path sequence with root")


def verify_disjoint_footprints(
    partitions: Sequence[Any],
    *,
    root: str | None = None,
    boundary_symbols: Iterable[str] = (),
    import_graph: Mapping[str, Any] | None = None,
    assume_pure: Iterable[str] = (),
) -> PartitionDisjointness:
    """Return DISJOINT only for a proved non-interacting partition pair.

    ``partitions`` may contain two :class:`Footprint` objects, two mappings with
    ``sources``/``files`` and optional footprint fields, or two path sequences
    when ``root`` is supplied.  Unknown calls, escaped mutable state, global
    writes, and side effects are always COUPLED.  Declared boundary symbols are
    read-only: they may be shared by reads, but any write is a conflict.
    """

    if len(partitions) != 2:
        raise ValueError("verify_disjoint_footprints expects exactly two partitions")
    analyzer = FootprintAnalyzer(assume_pure=assume_pure)
    # Indexing is optional enrichment only; AST verification remains the
    # fallback when the native reposearch extension is unavailable.
    indexed_files = 0
    if root is not None:
        try:
            from .. import _native

            indexed_files = len(_native.index_repo(root) or {})
        except Exception:
            indexed_files = 0
    resolver_sources: dict[str, str] = {}
    for partition in partitions:
        if not isinstance(partition, Mapping):
            continue
        sources = partition.get("sources")
        files = partition.get("files")
        if isinstance(sources, Mapping):
            resolver_sources.update({str(path): str(source) for path, source in sources.items()})
        elif isinstance(files, Mapping):
            resolver_sources.update({str(path): str(source) for path, source in files.items()})
    left = _coerce_partition(partitions[0], analyzer, root, resolver_sources)
    right = _coerce_partition(partitions[1], analyzer, root, resolver_sources)
    boundary = frozenset(str(item) for item in boundary_symbols)
    conflicts: set[str] = set()
    unknown: set[str] = set()
    for side, footprint in (("A", left), ("B", right)):
        unknown.update(f"{side}:unanalyzed:{name}" for name in footprint.unknown_calls)
        conflicts.update(f"{side}:effect:{name}" for name in footprint.effects - _READ_ONLY_EFFECTS)
        conflicts.update(f"{side}:boundary_write:{name}" for name in footprint.writes & boundary)
    for writer, reader, side in ((left, right, "A->B"), (right, left, "B->A")):
        shared_reads = (writer.writes & reader.reads) - boundary
        shared_writes = (writer.writes & reader.writes) - boundary
        conflicts.update(f"{side}:read_write:{name}" for name in shared_reads)
        conflicts.update(f"{side}:write_write:{name}" for name in shared_writes)
    status = "COUPLED" if conflicts or unknown else "DISJOINT"
    return PartitionDisjointness(
        status=status,
        conflicts=tuple(sorted(conflicts)),
        unknown=tuple(sorted(unknown)),
        boundary_symbols=boundary,
        footprints=(left, right),
        metadata={
            "root": root,
            "reposearch_files": indexed_files,
            "import_graph_supplied": import_graph is not None,
            "serialized": status == "COUPLED",
        },
    )
