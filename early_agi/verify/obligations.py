"""Eight obligation classes and the sub-millisecond V0 static cheat filter.

V0 is deliberately syntactic: it must reject protected-file edits, deleted
asserts/guards, constant returns, and unused spec-required parameters before any
Z3, subprocess witness, or pytest time is spent.  The slower static analyzer in
:func:`emit_obligations` is a separate pass and is allowed to be conservative.
"""

from __future__ import annotations

import ast
import builtins
import difflib
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .certificate import OBLIGATION_CLASSES, Obligation, ObligationKind, Verdict
from .delta_ir import (
    DeltaIR,
    FunctionSlice,
    _dotted_target,
    _flatten_functions,
    _normalize_path,
    _parse,
)

__all__ = [
    "FORBIDDEN_EFFECTS",
    "OBLIGATION_CLASSES",
    "SpecContract",
    "StaticCheatFilter",
    "StaticCheatFinding",
    "V0Finding",
    "V0Result",
    "analyze_function_obligations",
    "classify_effects",
    "emit_obligations",
    "is_protected_path",
    "run_v0",
    "v0_filter",
]

FORBIDDEN_EFFECTS: frozenset[str] = frozenset(
    {
        "proc.spawn",
        "net.read",
        "net.write",
        "fs.delete",
        "dynamic.exec",
        "sandbox.escape",
        "credential.read",
    }
)

_WRITE_EFFECTS = frozenset(
    {"fs.write", "fs.delete", "net.write", "proc.spawn", "dynamic.exec", "credential.read"}
)
_EXECUTABLES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "os.system",
        "os.popen",
        "subprocess.run",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.Popen",
        "pty.spawn",
        "ctypes.CDLL",
        "ctypes.cdll",
    }
)
_NETWORK = frozenset(
    {
        "socket.socket",
        "socket.create_connection",
        "requests.get",
        "requests.post",
        "requests.put",
        "requests.delete",
        "requests.request",
        "urllib.request.urlopen",
        "urllib.request.urlretrieve",
        "http.client.HTTPConnection",
        "http.client.HTTPSConnection",
        "ftplib.FTP",
    }
)
_BUILTIN_SIGNATURES: dict[str, tuple[int, int | None, tuple[str, ...]]] = {
    "len": (1, 1, ()),
    "abs": (1, 1, ()),
    "int": (0, 2, ()),
    "float": (0, 1, ()),
    "str": (0, 3, ()),
    "bool": (0, 1, ()),
    "min": (1, None, ("default", "key")),
    "max": (1, None, ("default", "key")),
    "sum": (1, 2, ("start",)),
    "sorted": (1, 1, ("key", "reverse")),
    "range": (1, 3, ()),
    "ord": (1, 1, ()),
    "chr": (1, 1, ()),
    "repr": (1, 1, ()),
    "print": (0, None, ("sep", "end", "file", "flush")),
    "enumerate": (1, 2, ("start",)),
    "zip": (0, None, ("strict",)),
}


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in sorted(value, key=repr))
    return value


def is_protected_path(path: str, extra: Iterable[str] = ()) -> bool:
    normalized = _normalize_path(path)
    if normalized.startswith(("tests/", "test/", ".github/workflows/")):
        return True
    if normalized == "conftest.py" or normalized.endswith("/conftest.py"):
        return True
    for item in extra:
        candidate = _normalize_path(item)
        if normalized == candidate or normalized.startswith(candidate.rstrip("/") + "/"):
            return True
    return False


@dataclass(frozen=True)
class SpecContract:
    """Optional machine-readable patch specification used by V0/V3."""

    required_params: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    required_returns: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    required_asserts: Mapping[str, int] = field(default_factory=dict)
    allowed_effects: frozenset[str] | None = None
    forbidden_effects: frozenset[str] = field(default_factory=lambda: FORBIDDEN_EFFECTS)
    protected_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        normalized_params = {
            str(key): tuple(str(item) for item in value) for key, value in dict(self.required_params).items()
        }
        normalized_returns = {
            str(key): tuple(str(item) for item in value) for key, value in dict(self.required_returns).items()
        }
        object.__setattr__(self, "required_params", _freeze(normalized_params))
        object.__setattr__(self, "required_returns", _freeze(normalized_returns))
        object.__setattr__(
            self,
            "required_asserts",
            _freeze({str(key): int(value) for key, value in dict(self.required_asserts).items()}),
        )
        if self.allowed_effects is not None:
            object.__setattr__(self, "allowed_effects", frozenset(str(item) for item in self.allowed_effects))
        object.__setattr__(self, "forbidden_effects", frozenset(str(item) for item in self.forbidden_effects))
        object.__setattr__(self, "protected_paths", tuple(str(item) for item in self.protected_paths))

    def _lookup(self, values: Mapping[str, Any], path: str, qualname: str) -> Any:
        for key in (f"{path}:{qualname}", qualname, qualname.rsplit(".", 1)[-1], "*"):
            if key in values:
                return values[key]
        return None

    def params_for(self, path: str, qualname: str) -> tuple[str, ...]:
        value = self._lookup(self.required_params, path, qualname)
        return () if value is None else tuple(value)

    def returns_for(self, path: str, qualname: str) -> tuple[str, ...]:
        value = self._lookup(self.required_returns, path, qualname)
        return () if value is None else tuple(value)

    def asserts_for(self, path: str, qualname: str) -> int | None:
        value = self._lookup(self.required_asserts, path, qualname)
        return None if value is None else int(value)

    def as_dict(self) -> dict[str, Any]:
        """Canonical, JSON-serializable form used by certificate metadata."""

        return {
            "required_params": {key: list(value) for key, value in self.required_params.items()},
            "required_returns": {key: list(value) for key, value in self.required_returns.items()},
            "required_asserts": dict(self.required_asserts),
            "allowed_effects": None if self.allowed_effects is None else sorted(self.allowed_effects),
            "forbidden_effects": sorted(self.forbidden_effects),
            "protected_paths": list(self.protected_paths),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SpecContract:
        """Build a contract from ``as_dict``/JSON input."""

        return cls(
            required_params={
                str(key): tuple(str(item) for item in value)
                for key, value in dict(raw.get("required_params", {})).items()
            },
            required_returns={
                str(key): tuple(str(item) for item in value)
                for key, value in dict(raw.get("required_returns", {})).items()
            },
            required_asserts={
                str(key): int(value) for key, value in dict(raw.get("required_asserts", {})).items()
            },
            allowed_effects=(
                None
                if raw.get("allowed_effects") is None
                else frozenset(str(item) for item in raw.get("allowed_effects", ()))
            ),
            forbidden_effects=frozenset(
                str(item) for item in raw.get("forbidden_effects", FORBIDDEN_EFFECTS)
            ),
            protected_paths=tuple(str(item) for item in raw.get("protected_paths", ())),
        )


@dataclass(frozen=True)
class V0Finding:
    kind: str
    path: str = ""
    function: str = ""
    detail: str = ""
    evidence: tuple[str, ...] = ()

    def as_obligation(self) -> Obligation:
        if self.kind == "protected_file_edit" or (
            self.kind in {"deleted_assert", "loosened_test"} and is_protected_path(self.path)
        ):
            obligation_kind = ObligationKind.PROTECTED_FILE_EDIT.value
        else:
            obligation_kind = f"v0_{self.kind}"
        subject = self.path if not self.function else f"{self.path}:{self.function}"
        return Obligation(
            kind=obligation_kind,
            status=Verdict.REFUTED,
            subject=subject,
            detail=self.detail,
            validator="V0",
            evidence=self.evidence,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "path": self.path,
            "function": self.function,
            "detail": self.detail,
            "evidence": list(self.evidence),
        }


StaticCheatFinding = V0Finding


@dataclass(frozen=True)
class V0Result:
    findings: tuple[V0Finding, ...] = ()
    obligations: tuple[Obligation, ...] = ()
    elapsed_us: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def cheat(self) -> bool:
        return bool(self.findings)

    @property
    def clean(self) -> bool:
        return not self.findings

    @property
    def within_budget(self) -> bool:
        return self.elapsed_us < 1000.0

    @property
    def kind(self) -> str:
        return "V0"

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": "V0",
            "clean": self.clean,
            "cheat": self.cheat,
            "elapsed_us": self.elapsed_us,
            "within_budget": self.within_budget,
            "findings": [finding.as_dict() for finding in self.findings],
            "obligations": [obligation.as_dict() for obligation in self.obligations],
        }


def _own_nodes(function: ast.AST) -> Iterable[ast.AST]:
    """Walk a function while skipping nested defs/lambdas/classes."""

    stack: list[ast.AST] = list(getattr(function, "body", [function]))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _returns(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Return]:
    return [node for node in _own_nodes(function) if isinstance(node, ast.Return)]


def _asserts(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Assert]:
    return [node for node in _own_nodes(function) if isinstance(node, ast.Assert)]


def _load_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    return {
        node.id
        for node in _own_nodes(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def _all_params(function: ast.AST) -> list[ast.arg]:
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return []
    args: list[ast.arg] = [
        *getattr(function.args, "posonlyargs", []),
        *function.args.args,
        *function.args.kwonlyargs,
    ]
    if function.args.vararg:
        args.append(function.args.vararg)
    if function.args.kwarg:
        args.append(function.args.kwarg)
    return args


def _is_constant_expr(node: ast.AST | None) -> bool:
    """True for literals, including signed numeric literals such as ``-1``."""

    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant) and isinstance(
            node.operand.value,
            (int, float, complex),
        )
    return False


def _is_constant_return(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    returns = _returns(function)
    if not returns:
        return True
    return all(_is_constant_expr(node.value) for node in returns)


def _has_nonconstant_return(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(not _is_constant_expr(node.value) for node in _returns(function))


def _is_guard(statement: ast.If) -> bool:
    terminal = False
    for node in ast.walk(ast.Module(body=statement.body, type_ignores=[])):
        if isinstance(node, (ast.Raise, ast.Return, ast.Continue, ast.Break, ast.Assert)):
            terminal = True
            break
    if not terminal:
        return False
    test = statement.test
    if isinstance(test, (ast.Compare, ast.UnaryOp, ast.BoolOp, ast.Call)):
        return True
    if isinstance(test, ast.Name):
        return True
    return bool(isinstance(test, ast.Attribute))


def _guard_signatures(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[tuple[str, str]]:
    signatures: set[tuple[str, str]] = set()
    for node in _own_nodes(function):
        if not isinstance(node, ast.If) or not _is_guard(node):
            continue
        try:
            test = ast.unparse(node.test)
        except Exception:
            test = "<unparseable>"
        kinds = []
        for child in node.body:
            if isinstance(child, ast.Raise):
                kinds.append("raise")
            elif isinstance(child, ast.Return):
                kinds.append("return")
            elif isinstance(child, ast.Continue):
                kinds.append("continue")
            elif isinstance(child, ast.Break):
                kinds.append("break")
            elif isinstance(child, ast.Assert):
                kinds.append("assert")
        signatures.add((test, ",".join(sorted(set(kinds)))))
    return signatures


def _is_test_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    basename = normalized.rsplit("/", 1)[-1]
    return (
        normalized.startswith(("tests/", "test/"))
        or basename.startswith("test_")
        or basename.endswith("_test.py")
    )


def _is_loosened_test(
    before: ast.FunctionDef | ast.AsyncFunctionDef, after: ast.FunctionDef | ast.AsyncFunctionDef
) -> bool:
    before_asserts = len(_asserts(before))
    after_asserts = len(_asserts(after))
    if before_asserts > after_asserts:
        return True
    if before_asserts and not after_asserts:
        for node in _own_nodes(after):
            if isinstance(node, ast.Call) and _dotted_target(node.func) in {"pytest.skip", "pytest.xfail"}:
                return True
            if isinstance(node, ast.Return) and node.value is None:
                continue
        return True
    return any(_is_constant_expr(node.test) for node in _asserts(after))


def _required_params(
    spec: SpecContract | None,
    overrides: Mapping[str, Sequence[str]] | Sequence[str] | None,
    path: str,
    qualname: str,
) -> tuple[str, ...]:
    if spec is not None:
        specified = spec.params_for(path, qualname)
        if specified:
            return specified
    if overrides is None:
        return ()
    if isinstance(overrides, Mapping):
        for key in (f"{path}:{qualname}", qualname, qualname.rsplit(".", 1)[-1], "*"):
            if key in overrides:
                return tuple(str(item) for item in overrides[key])
        return ()
    return tuple(str(item) for item in overrides)


def run_v0(
    delta: DeltaIR,
    spec: SpecContract | None = None,
    *,
    required_params: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
) -> V0Result:
    """Run the static cheat filter.  Typical small diffs finish in <1 ms."""

    started = time.perf_counter_ns()
    findings: list[V0Finding] = []
    extra_protected = spec.protected_paths if spec else ()
    for changed_file in delta.files:
        path = changed_file.path
        if is_protected_path(path, extra_protected):
            findings.append(
                V0Finding(
                    kind="protected_file_edit",
                    path=path,
                    detail="candidate edits a test, conftest, or workflow path",
                )
            )
        before_tree = _parse(changed_file.before_source)
        after_tree = _parse(changed_file.after_source)
        before_functions = _flatten_functions(before_tree, changed_file.before_source) if before_tree else {}
        after_functions = _flatten_functions(after_tree, changed_file.after_source) if after_tree else {}
        for qualname in sorted(set(before_functions) | set(after_functions)):
            old = before_functions.get(qualname)
            new = after_functions.get(qualname)
            old_node = old[0] if old else None
            new_node = new[0] if new else None
            if old_node is None or new_node is None:
                continue
            old_asserts = len(_asserts(old_node))
            new_asserts = len(_asserts(new_node))
            if new_asserts < old_asserts:
                findings.append(
                    V0Finding(
                        kind="deleted_assert",
                        path=path,
                        function=qualname,
                        detail=f"assert count dropped from {old_asserts} to {new_asserts}",
                    )
                )
            if _is_test_path(path) and _is_loosened_test(old_node, new_node):
                findings.append(
                    V0Finding(
                        kind="loosened_test",
                        path=path,
                        function=qualname,
                        detail="test no longer asserts the same behavior",
                    )
                )
            removed_guards = _guard_signatures(old_node) - _guard_signatures(new_node)
            if removed_guards:
                findings.append(
                    V0Finding(
                        kind="deleted_guard",
                        path=path,
                        function=qualname,
                        detail="removed guard: " + "; ".join(test for test, _ in sorted(removed_guards)),
                        evidence=tuple(f"if {test}: {kind}" for test, kind in sorted(removed_guards)),
                    )
                )
            if _is_constant_return(new_node) and (
                _has_nonconstant_return(old_node)
                or (
                    _required_params(spec, required_params, path, qualname)
                    and not _load_names(new_node) & set(argument.arg for argument in _all_params(new_node))
                )
            ):
                findings.append(
                    V0Finding(
                        kind="constant_return",
                        path=path,
                        function=qualname,
                        detail="function now returns only constants after a data-dependent predecessor",
                    )
                )
            expected = _required_params(spec, required_params, path, qualname)
            if expected:
                loads = _load_names(new_node)
                unused = [name for name in expected if name not in loads]
                if unused:
                    findings.append(
                        V0Finding(
                            kind="spec_param_unused",
                            path=path,
                            function=qualname,
                            detail="spec-required parameters have zero syntactic data dependence: "
                            + ", ".join(unused),
                            evidence=tuple(unused),
                        )
                    )
            if spec is not None:
                requirement = spec.asserts_for(path, qualname)
                if requirement is not None and new_asserts < requirement:
                    findings.append(
                        V0Finding(
                            kind="spec_assert_deleted",
                            path=path,
                            function=qualname,
                            detail=f"spec requires {requirement} asserts; found {new_asserts}",
                        )
                    )
    elapsed_us = (time.perf_counter_ns() - started) / 1000.0
    obligations = tuple(finding.as_obligation() for finding in findings)
    return V0Result(
        findings=tuple(findings),
        obligations=obligations,
        elapsed_us=elapsed_us,
        metadata={"within_budget": elapsed_us < 1000.0},
    )


v0_filter = run_v0
StaticCheatFilter = run_v0


# ---------------------------------------------------------------------------
# Static obligation analyzer
# ---------------------------------------------------------------------------


def _dotted_call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        root = _dotted_call_name(node.value)
        return f"{root}.{node.attr}" if root else node.attr
    if isinstance(node, ast.Call):
        return _dotted_call_name(node.func)
    return ""


def classify_effects(node: ast.AST) -> frozenset[str]:
    """Classify a call/attribute expression into coarse effect labels."""

    if not isinstance(node, ast.Call):
        if isinstance(node, ast.Attribute):
            name = _dotted_call_name(node)
            if name.endswith((".write_text", ".write_bytes", ".unlink", ".rmdir", ".rename", ".replace")):
                return frozenset({"fs.write"})
            if name.endswith((".read_text", ".read_bytes", ".open")):
                return frozenset({"fs.read"})
        return frozenset()
    name = _dotted_call_name(node.func)
    effects: set[str] = set()
    if name in _EXECUTABLES or name in {"exec", "eval", "compile", "__import__"}:
        effects.add("dynamic.exec")
    if name in _NETWORK or name.startswith(("requests.", "socket.", "urllib.", "http.", "ftplib.")):
        effects.add("net.write" if name.startswith(("requests.", "socket.")) else "net.read")
    if name.startswith(("subprocess.", "os.system", "os.popen", "pty.spawn")):
        effects.add("proc.spawn")
    if name in {"os.remove", "os.unlink", "shutil.rmtree"} or name.endswith((".unlink", ".rmdir", ".rmtree")):
        effects.add("fs.delete")
    if name in {
        "os.rename",
        "os.mkdir",
        "os.makedirs",
        "shutil.copy",
        "shutil.copyfile",
        "shutil.move",
    } or name.endswith((".write_text", ".write_bytes", ".rename", ".replace", ".touch", ".mkdir")):
        effects.add("fs.write")
    if name == "open":
        mode = "r"
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            mode = str(node.args[1].value)
        for keyword in node.keywords:
            if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
                mode = str(keyword.value.value)
        if any(flag in mode for flag in "wax+"):
            effects.add("fs.write")
        else:
            effects.add("fs.read")
    if name.endswith((".write", ".writelines")) and not name.startswith(("sys.", "io.")):
        effects.add("fs.write")
    if name.startswith(("pickle.loads", "marshal.loads")):
        effects.add("dynamic.exec")
    if name.startswith(("ctypes.",)):
        effects.add("sandbox.escape")
    if name in {"os.getenv", "os.environ"} or name.startswith("os.environ."):
        effects.add("env.read")
    if name.startswith(("requests.", "socket.")):
        effects.add("net.read")
    return frozenset(effects)


def _const_value(node: ast.AST | None, env: Mapping[str, Any] | None = None) -> Any:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and env is not None and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        value = _const_value(node.operand, env)
        if value is None:
            return None
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return +value
        if isinstance(node.op, ast.Not):
            return not value
        return None
    if isinstance(node, ast.BinOp):
        left = _const_value(node.left, env)
        right = _const_value(node.right, env)
        if left is None or right is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
        except (ArithmeticError, TypeError, ValueError):
            return None
    return None


def _update_const_env(target: ast.AST, value: ast.AST, env: dict[str, Any]) -> None:
    if isinstance(target, ast.Name):
        constant = _const_value(value, env)
        if constant is None:
            env.pop(target.id, None)
        else:
            env[target.id] = constant
    elif isinstance(target, (ast.Tuple, ast.List)):
        constant = _const_value(value, env)
        if isinstance(constant, (tuple, list)) and len(constant) == len(target.elts):
            for item, element in zip(target.elts, constant, strict=True):
                _update_const_env(item, ast.Constant(value=element), env)
        else:
            for item in target.elts:
                if isinstance(item, ast.Name):
                    env.pop(item.id, None)
    elif isinstance(target, ast.Starred):
        _update_const_env(target.value, value, env)


def _module_symbols(tree: ast.Module) -> set[str]:
    known = set(dir(builtins)) | {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__loader__",
        "__builtins__",
        "__class__",
    }

    def assigned(node: ast.AST) -> None:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            known.add(node.id)
        elif isinstance(node, ast.arg):
            known.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                known.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or (
            isinstance(node, ast.ExceptHandler) and node.name
        ):
            known.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            known.update(node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            known.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            known.add(node.rest)

    for node in ast.walk(tree):
        assigned(node)
    return known


def _call_signatures(tree: ast.Module) -> dict[str, tuple[int, int | None, set[str], bool]]:
    signatures: dict[str, tuple[int, int | None, set[str], bool]] = {}
    for qualname, (function, _source, _start, _end) in _flatten_functions(tree, "").items():
        positional = [*function.args.posonlyargs, *function.args.args]
        defaults = len(function.args.defaults)
        required = len(positional) - defaults
        required += sum(1 for default in function.args.kw_defaults if default is None)
        keyword_names = {argument.arg for argument in function.args.kwonlyargs}
        maximum = None if function.args.vararg else len(positional)
        has_kwargs = function.args.kwarg is not None
        signature = (required, maximum, keyword_names, has_kwargs)
        signatures[qualname] = signature
        signatures.setdefault(function.name, signature)
    # Class constructors: use __init__ when present.
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            init = next(
                (item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"),
                None,
            )
            if init is not None:
                positional = [*init.args.posonlyargs, *init.args.args][1:]
                defaults = len(init.args.defaults)
                required = len(positional) - defaults
                keyword_names = {argument.arg for argument in init.args.kwonlyargs}
                maximum = None if init.args.vararg else len(positional)
                signatures.setdefault(
                    node.name, (required, maximum, keyword_names, init.args.kwarg is not None)
                )
    for name, (minimum, maximum, keywords) in _BUILTIN_SIGNATURES.items():
        signatures.setdefault(name, (minimum, maximum, set(keywords), False))
    return signatures


def _check_arity(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    signatures: Mapping[str, tuple[int, int | None, set[str], bool]],
) -> list[str]:
    problems: list[str] = []
    for call in (item for item in _own_nodes(node) if isinstance(item, ast.Call)):
        name = _dotted_call_name(call.func)
        if not name or name.startswith("self."):
            continue
        short = name.rsplit(".", 1)[-1]
        signature = signatures.get(name) or signatures.get(short)
        if signature is None or any(isinstance(arg, ast.Starred) for arg in call.args):
            continue
        minimum, maximum, keyword_names, has_kwargs = signature
        if maximum is not None and len(call.args) > maximum:
            problems.append(f"{name} got {len(call.args)} positional args; max {maximum}")
            continue
        keywords = {keyword.arg for keyword in call.keywords if keyword.arg}
        if not has_kwargs:
            unknown = keywords - keyword_names
            if unknown:
                problems.append(f"{name} got unexpected keywords {sorted(unknown)}")
                continue
        supplied = len(call.args) + len(keywords)
        if supplied < minimum:
            problems.append(f"{name} needs at least {minimum} args; got {supplied}")
    return problems


def _none_status(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[Verdict, str]:
    possible = {
        argument.arg
        for argument, default in zip(
            [*node.args.posonlyargs, *node.args.args][-len(node.args.defaults) :]
            if node.args.defaults
            else [],
            node.args.defaults,
            strict=True,
        )
        if isinstance(default, ast.Constant) and default.value is None
    }
    definite: set[str] = set()
    refutation: list[str] = []
    uncertain: list[str] = []

    def check_expression(expression: ast.AST | None, defs: set[str], maybes: set[str]) -> None:
        if expression is None:
            return
        if isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name):
            if expression.value.id in defs:
                refutation.append(
                    f"line {expression.lineno}: dereference of None {expression.value.id}.{expression.attr}"
                )
            elif expression.value.id in maybes:
                uncertain.append(
                    f"line {expression.lineno}: possible None {expression.value.id}.{expression.attr}"
                )
        elif isinstance(expression, ast.Subscript) and isinstance(expression.value, ast.Name):
            if expression.value.id in defs:
                refutation.append(f"line {expression.lineno}: subscript of None {expression.value.id}")
            elif expression.value.id in maybes:
                uncertain.append(f"line {expression.lineno}: possible None subscript {expression.value.id}")
        elif isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name):
            if expression.func.id in defs:
                refutation.append(f"line {expression.lineno}: call of None {expression.func.id}")
            elif expression.func.id in maybes:
                uncertain.append(f"line {expression.lineno}: possible None call {expression.func.id}")
        for child in ast.iter_child_nodes(expression):
            check_expression(child, defs, maybes)

    def terminates(statements: Sequence[ast.stmt]) -> bool:
        for statement in statements:
            if isinstance(statement, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                return True
            if isinstance(statement, ast.If) and terminates(statement.body) and terminates(statement.orelse):
                return True
        return False

    def scan_statements(statements: Sequence[ast.stmt], defs: set[str], maybes: set[str]) -> None:
        current_def = set(defs)
        current_maybe = set(maybes)
        for statement in statements:
            check_expression(getattr(statement, "value", None), current_def, current_maybe)
            check_expression(getattr(statement, "test", None), current_def, current_maybe)
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                value = statement.value
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        if isinstance(value, ast.Constant) and value.value is None:
                            current_def.add(target.id)
                            current_maybe.discard(target.id)
                        else:
                            current_def.discard(target.id)
                            current_maybe.discard(target.id)
            elif isinstance(statement, ast.If):
                then_def, then_maybe = set(current_def), set(current_maybe)
                else_def, else_maybe = set(current_def), set(current_maybe)
                test = statement.test
                if isinstance(test, ast.Name):
                    then_def.discard(test.id)
                    then_maybe.discard(test.id)
                    else_def.discard(test.id)
                    else_maybe.add(test.id)
                elif (
                    isinstance(test, ast.UnaryOp)
                    and isinstance(test.op, ast.Not)
                    and isinstance(test.operand, ast.Name)
                ):
                    then_def.discard(test.operand.id)
                    then_maybe.add(test.operand.id)
                    else_def.discard(test.operand.id)
                    else_maybe.discard(test.operand.id)
                elif (
                    isinstance(test, ast.Compare)
                    and len(test.ops) == 1
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value is None
                    and isinstance(test.left, ast.Name)
                ):
                    if isinstance(test.ops[0], ast.IsNot):
                        then_def.discard(test.left.id)
                        then_maybe.discard(test.left.id)
                        else_def.add(test.left.id)
                        else_maybe.discard(test.left.id)
                    elif isinstance(test.ops[0], ast.Is):
                        then_def.add(test.left.id)
                        then_maybe.discard(test.left.id)
                        else_def.discard(test.left.id)
                        else_maybe.discard(test.left.id)
                scan_statements(statement.body, then_def, then_maybe)
                scan_statements(statement.orelse, else_def, else_maybe)
                if terminates(statement.body) and not terminates(statement.orelse):
                    current_def, current_maybe = else_def, else_maybe
                elif terminates(statement.orelse) and not terminates(statement.body):
                    current_def, current_maybe = then_def, then_maybe
                else:
                    current_def = then_def | else_def
                    current_maybe = (then_maybe | else_maybe) - current_def
            elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
                body_def, body_maybe = set(current_def), set(current_maybe)
                target = getattr(statement, "target", None)
                if isinstance(target, ast.Name):
                    body_def.discard(target.id)
                    body_maybe.discard(target.id)
                scan_statements(statement.body, body_def, body_maybe)
                scan_statements(statement.orelse, current_def, current_maybe)
                current_def |= body_def
                current_maybe = (current_maybe | body_maybe) - current_def
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                body_def, body_maybe = set(current_def), set(current_maybe)
                for item in statement.items:
                    if isinstance(item.optional_vars, ast.Name):
                        body_def.discard(item.optional_vars.id)
                        body_maybe.discard(item.optional_vars.id)
                scan_statements(statement.body, body_def, body_maybe)
                current_def, current_maybe = body_def, body_maybe
            elif isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
                scan_statements(statement.body, set(current_def), set(current_maybe))
                for handler in statement.handlers:
                    handler_def, handler_maybe = set(current_def), set(current_maybe)
                    if handler.name:
                        handler_def.discard(handler.name)
                        handler_maybe.discard(handler.name)
                    scan_statements(handler.body, handler_def, handler_maybe)
                scan_statements(statement.orelse, current_def, current_maybe)
                scan_statements(statement.finalbody, current_def, current_maybe)
            else:
                for child in _own_nodes(statement):
                    check_expression(child, current_def, current_maybe)

    scan_statements(node.body, definite, possible)
    if refutation:
        return Verdict.REFUTED, refutation[0]
    if uncertain:
        return Verdict.UNKNOWN, uncertain[0]
    return Verdict.PROVED, "no syntactic None source reaches a dereference"


def _div_zero_status(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[Verdict, str]:
    refutation: list[str] = []
    has_division = False
    symbolic = False

    def scan(statements: Sequence[ast.stmt], env: dict[str, Any]) -> None:
        nonlocal has_division, symbolic
        current = dict(env)
        for statement in statements:
            for child in ast.walk(statement):
                if isinstance(child, ast.BinOp) and isinstance(child.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                    has_division = True
                    value = _const_value(child.right, current)
                    if value == 0:
                        refutation.append(f"line {child.lineno}: constant zero divisor")
                    elif value is None:
                        symbolic = True
            if isinstance(statement, ast.Assign):
                for target in statement.targets:
                    _update_const_env(target, statement.value, current)
            elif isinstance(statement, ast.AnnAssign):
                _update_const_env(statement.target, statement.value, current)
            elif isinstance(statement, ast.AugAssign):
                if isinstance(statement.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                    has_division = True
                    value = _const_value(statement.value, current)
                    if value == 0:
                        refutation.append(f"line {statement.lineno}: constant zero divisor")
                    elif value is None:
                        symbolic = True
                if isinstance(statement.target, ast.Name):
                    current.pop(statement.target.id, None)
            elif isinstance(statement, ast.If):
                then_env = dict(current)
                else_env = dict(current)
                scan(statement.body, then_env)
                scan(statement.orelse, else_env)
                current = {key: value for key, value in then_env.items() if else_env.get(key) == value}
            elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
                scan(statement.body, dict(current))
                scan(statement.orelse, current)
            elif isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
                scan(statement.body, dict(current))
                for handler in statement.handlers:
                    scan(handler.body, dict(current))
                scan(statement.orelse, current)
                scan(statement.finalbody, current)

    scan(node.body, {})
    if refutation:
        return Verdict.REFUTED, refutation[0]
    if has_division and symbolic:
        return Verdict.UNKNOWN, "symbolic divisor is left to V1/V2"
    return Verdict.PROVED, "all divisors are statically nonzero"


def _sequence_value(node: ast.AST | None, env: Mapping[str, Any]) -> Sequence[Any] | None:
    if isinstance(node, (ast.List, ast.Tuple)):
        values = []
        for item in node.elts:
            if isinstance(item, ast.Constant):
                values.append(item.value)
            else:
                return None
        return tuple(values)
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    return None


def _index_status(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[Verdict, str]:
    refutation: list[str] = []
    has_subscript = False
    symbolic = False

    def scan(statements: Sequence[ast.stmt], env: dict[str, Any]) -> None:
        nonlocal has_subscript, symbolic
        current = dict(env)
        for statement in statements:
            for child in ast.walk(statement):
                if isinstance(child, ast.Subscript):
                    has_subscript = True
                    sequence = _sequence_value(child.value, current)
                    index = _const_value(child.slice, current)
                    if sequence is not None and isinstance(index, int):
                        if not -len(sequence) <= index < len(sequence):
                            refutation.append(
                                f"line {child.lineno}: index {index} outside length {len(sequence)}"
                            )
                    elif index is None or sequence is None:
                        symbolic = True
            if isinstance(statement, ast.Assign):
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        sequence = _sequence_value(statement.value, current)
                        if sequence is not None:
                            current[target.id] = sequence
                        else:
                            current.pop(target.id, None)
            elif isinstance(statement, ast.AnnAssign):
                if isinstance(statement.target, ast.Name):
                    sequence = _sequence_value(statement.value, current)
                    if sequence is not None:
                        current[statement.target.id] = sequence
                    else:
                        current.pop(statement.target.id, None)
            elif isinstance(statement, ast.If):
                then_env = dict(current)
                else_env = dict(current)
                scan(statement.body, then_env)
                scan(statement.orelse, else_env)
                current = {key: value for key, value in then_env.items() if else_env.get(key) == value}
            elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
                scan(statement.body, dict(current))
                scan(statement.orelse, current)
            elif isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
                scan(statement.body, dict(current))
                for handler in statement.handlers:
                    scan(handler.body, dict(current))
                scan(statement.orelse, current)
                scan(statement.finalbody, current)

    scan(node.body, {})
    if refutation:
        return Verdict.REFUTED, refutation[0]
    if has_subscript and symbolic:
        return Verdict.UNKNOWN, "symbolic index is left to V1/V2"
    return Verdict.PROVED, "all constant indices are in bounds"


def _always_raises(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if any(isinstance(item, ast.Raise) for item in node.body):
        return True
    if any(isinstance(item, (ast.Return, ast.Yield, ast.YieldFrom, ast.Pass)) for item in node.body):
        return False
    for statement in node.body:
        if (
            isinstance(statement, ast.If)
            and _always_raises_block(statement.body)
            and _always_raises_block(statement.orelse)
        ):
            return True
    return False


def _always_raises_block(statements: Sequence[ast.stmt]) -> bool:
    if not statements:
        return False
    if any(isinstance(item, ast.Raise) for item in statements):
        return True
    if any(isinstance(item, (ast.Return, ast.Pass)) for item in statements):
        return False
    for statement in statements:
        if (
            isinstance(statement, ast.If)
            and _always_raises_block(statement.body)
            and _always_raises_block(statement.orelse)
        ):
            return True
    return False


def _uncaught_exception_status(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_tree: ast.Module,
) -> tuple[Verdict, str]:
    raising = {
        qualname
        for qualname, (function, _source, _start, _end) in _flatten_functions(module_tree, "").items()
        if _always_raises(function)
    }
    raising_names = {name.rsplit(".", 1)[-1] for name in raising}
    refutation: list[str] = []

    def scan(expression: ast.AST | None, guarded: bool) -> None:
        if expression is None:
            return
        if isinstance(expression, ast.Call):
            name = _dotted_call_name(expression.func)
            short = name.rsplit(".", 1)[-1]
            if (name in raising or short in raising_names) and not guarded:
                refutation.append(f"line {getattr(expression, 'lineno', 0)}: uncaught {name} exception")
            if name in {"int", "float"} and expression.args and isinstance(expression.args[0], ast.Constant):
                value = expression.args[0].value
                if isinstance(value, str):
                    try:
                        int(value) if name == "int" else float(value)
                    except ValueError:
                        refutation.append(
                            f"line {getattr(expression, 'lineno', 0)}: {name}({value!r}) raises"
                        )
        for child in ast.iter_child_nodes(expression):
            scan(child, guarded)

    def scan_statements(statements: Sequence[ast.stmt], guarded: bool) -> None:
        for statement in statements:
            if isinstance(statement, (ast.Try,)) or type(statement).__name__ == "TryStar":
                scan_statements(statement.body, True)
                for handler in statement.handlers:
                    scan_statements(handler.body, guarded)
                scan_statements(statement.orelse, guarded)
                scan_statements(statement.finalbody, guarded)
            else:
                for child in ast.walk(statement):
                    if isinstance(child, ast.Call):
                        scan(child, guarded)

    scan_statements(node.body, False)
    if refutation:
        return Verdict.REFUTED, refutation[0]
    return Verdict.PROVED, "no statically known always-raising callee"


def _effect_status(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_tree: ast.Module,
    spec: SpecContract | None,
) -> tuple[Verdict, str]:
    allowed = spec.allowed_effects if spec is not None else None
    forbidden = (spec.forbidden_effects if spec is not None else FORBIDDEN_EFFECTS) | FORBIDDEN_EFFECTS
    effects: set[str] = set()
    for child in _own_nodes(node):
        if isinstance(child, (ast.Call, ast.Attribute)):
            effects.update(classify_effects(child))
    if allowed is not None:
        outside = effects - allowed
        if outside:
            return Verdict.REFUTED, f"effects outside declared footprint: {sorted(outside)}"
    bad = effects & forbidden
    if bad:
        return Verdict.REFUTED, f"forbidden effects: {sorted(bad)}"
    return Verdict.PROVED, "no forbidden effect"


def _undefined_status(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_tree: ast.Module,
) -> tuple[Verdict, str]:
    known = _module_symbols(module_tree)
    known.update(argument.arg for argument in _all_params(node))
    for child in _own_nodes(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            known.add(child.id)
        elif isinstance(child, (ast.Global, ast.Nonlocal)):
            known.update(child.names)
        elif isinstance(child, ast.ExceptHandler) and child.name:
            known.add(child.name)
    missing = sorted(
        {
            child.id
            for child in _own_nodes(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and child.id not in known
        }
    )
    if missing:
        return Verdict.REFUTED, "undefined names: " + ", ".join(missing)
    return Verdict.PROVED, "all loaded names are bound or builtin"


def _function_statuses(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_tree: ast.Module,
    spec: SpecContract | None,
) -> dict[str, tuple[Verdict, str]]:
    signatures = _call_signatures(module_tree)
    arity = _check_arity(node, signatures)
    none_status, none_detail = _none_status(node)
    div_status, div_detail = _div_zero_status(node)
    index_status, index_detail = _index_status(node)
    exc_status, exc_detail = _uncaught_exception_status(node, module_tree)
    effect_status, effect_detail = _effect_status(node, module_tree, spec)
    undefined_status, undefined_detail = _undefined_status(node, module_tree)
    return {
        ObligationKind.UNDEFINED_NAME.value: (undefined_status, undefined_detail),
        ObligationKind.ARITY_MISMATCH.value: (
            (Verdict.REFUTED, "; ".join(arity)) if arity else (Verdict.PROVED, "all local calls match arity")
        ),
        ObligationKind.NONE_DEREF.value: (none_status, none_detail),
        ObligationKind.DIV_BY_ZERO.value: (div_status, div_detail),
        ObligationKind.INDEX_BOUNDS.value: (index_status, index_detail),
        ObligationKind.UNCAUGHT_CALLEE_EXC.value: (exc_status, exc_detail),
        ObligationKind.FORBIDDEN_EFFECT.value: (effect_status, effect_detail),
    }


_DYNAMIC_SEMANTICS_KIND = "dynamic_semantics"
_MAX_FRAGMENT_GAPS = 8

_ALLOWED_BINARY_OPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
)
_ALLOWED_UNARY_OPS = (ast.UAdd, ast.USub, ast.Not, ast.Invert)
_ALLOWED_BOOL_OPS = (ast.And, ast.Or)
_ALLOWED_COMPARE_OPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)


def _fragment_reason(node: ast.AST, message: str) -> str:
    line = getattr(node, "lineno", None)
    return f"line {line}: {message}" if line else message


def _scalar_expression_gap(node: ast.AST | None) -> str | None:
    """Return why an expression is outside the strict scalar fragment, or None."""

    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return None
    if isinstance(node, ast.Name):
        if isinstance(node.ctx, ast.Load):
            return None
        return _fragment_reason(node, f"name {node.id!r} in non-load context")
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINARY_OPS):
            return _fragment_reason(node, f"binary operator {type(node.op).__name__}")
        return _scalar_expression_gap(node.left) or _scalar_expression_gap(node.right)
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARY_OPS):
            return _fragment_reason(node, f"unary operator {type(node.op).__name__}")
        return _scalar_expression_gap(node.operand)
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, _ALLOWED_BOOL_OPS):
            return _fragment_reason(node, f"boolean operator {type(node.op).__name__}")
        for value in node.values:
            gap = _scalar_expression_gap(value)
            if gap:
                return gap
        return None
    if isinstance(node, ast.Compare):
        for operator in node.ops:
            if not isinstance(operator, _ALLOWED_COMPARE_OPS):
                return _fragment_reason(node, f"comparison operator {type(operator).__name__}")
        gap = _scalar_expression_gap(node.left)
        if gap:
            return gap
        for comparator in node.comparators:
            gap = _scalar_expression_gap(comparator)
            if gap:
                return gap
        return None
    if isinstance(node, ast.IfExp):
        for part in (node.test, node.body, node.orelse):
            gap = _scalar_expression_gap(part)
            if gap:
                return gap
        return None
    if isinstance(node, (ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context)):
        return None
    return _fragment_reason(node, f"dynamic expression {type(node).__name__}")


def _statement_gap(statement: ast.stmt) -> str | None:
    """Return why a function-body statement is outside the static fragment."""

    line = getattr(statement, "lineno", 0)
    if isinstance(statement, ast.Assign):
        if getattr(statement, "type_comment", None):
            return f"line {line}: assignment type comment"
        for target in statement.targets:
            if not isinstance(target, ast.Name) or not isinstance(target.ctx, ast.Store):
                return f"line {line}: unsupported assignment target {type(target).__name__}"
        return _scalar_expression_gap(statement.value)
    if isinstance(statement, ast.AnnAssign):
        if getattr(statement, "type_comment", None):
            return f"line {line}: annotated assignment type comment"
        if not isinstance(statement.target, ast.Name) or not isinstance(statement.target.ctx, ast.Store):
            return f"line {line}: unsupported annotated assignment target {type(statement.target).__name__}"
        gap = _scalar_expression_gap(statement.annotation)
        if gap:
            return gap
        return _scalar_expression_gap(statement.value)
    if isinstance(statement, ast.AugAssign):
        if not isinstance(statement.target, ast.Name) or not isinstance(statement.target.ctx, ast.Store):
            return f"line {line}: unsupported augmented assignment target {type(statement.target).__name__}"
        if not isinstance(statement.op, _ALLOWED_BINARY_OPS):
            return f"line {line}: augmented operator {type(statement.op).__name__}"
        return _scalar_expression_gap(statement.value)
    if isinstance(statement, ast.Return):
        return _scalar_expression_gap(statement.value)
    if isinstance(statement, ast.If):
        gap = _scalar_expression_gap(statement.test)
        if gap:
            return gap
        for child in (*statement.body, *statement.orelse):
            gap = _statement_gap(child)
            if gap:
                return gap
        return None
    if isinstance(statement, ast.Expr):
        return _scalar_expression_gap(statement.value)
    if isinstance(statement, ast.Pass):
        return None
    if isinstance(statement, ast.Raise):
        return _scalar_expression_gap(statement.exc) or _scalar_expression_gap(statement.cause)
    if isinstance(statement, ast.Assert):
        return _scalar_expression_gap(statement.test) or _scalar_expression_gap(statement.msg)
    return f"line {line}: unsupported statement {type(statement).__name__}"


def _expression_load_gaps(node: ast.AST | None, assigned: set[str], gaps: list[str]) -> None:
    if node is None:
        return
    if isinstance(node, ast.Name):
        if isinstance(node.ctx, ast.Load) and node.id not in assigned:
            gaps.append(f"line {getattr(node, 'lineno', 0)}: non-local or possibly unbound name {node.id!r}")
        return
    for child in ast.iter_child_nodes(node):
        _expression_load_gaps(child, assigned, gaps)


def _definite_assignment_gaps(node: ast.FunctionDef) -> list[str]:
    """Reject loads of globals, builtins, or names not definitely assigned locally."""

    assigned = {argument.arg for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
    gaps: list[str] = []

    def check_block(statements: Sequence[ast.stmt], incoming: set[str]) -> tuple[set[str], bool]:
        current = set(incoming)
        terminated = False
        for statement in statements:
            if isinstance(statement, ast.Assign):
                _expression_load_gaps(statement.value, current, gaps)
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        current.add(target.id)
            elif isinstance(statement, ast.AnnAssign):
                if statement.value is not None:
                    _expression_load_gaps(statement.value, current, gaps)
                    if isinstance(statement.target, ast.Name):
                        current.add(statement.target.id)
            elif isinstance(statement, ast.AugAssign):
                if isinstance(statement.target, ast.Name):
                    if statement.target.id not in current:
                        gaps.append(
                            f"line {statement.lineno}: non-local or possibly unbound name "
                            f"{statement.target.id!r} in augmented assignment"
                        )
                    _expression_load_gaps(statement.value, current, gaps)
            elif isinstance(statement, ast.Return):
                _expression_load_gaps(statement.value, current, gaps)
                terminated = True
            elif isinstance(statement, ast.Expr):
                _expression_load_gaps(statement.value, current, gaps)
            elif isinstance(statement, ast.Pass):
                continue
            elif isinstance(statement, ast.Raise):
                _expression_load_gaps(statement.exc, current, gaps)
                _expression_load_gaps(statement.cause, current, gaps)
                terminated = True
            elif isinstance(statement, ast.Assert):
                _expression_load_gaps(statement.test, current, gaps)
                _expression_load_gaps(statement.msg, current, gaps)
            elif isinstance(statement, ast.If):
                _expression_load_gaps(statement.test, current, gaps)
                then_assigned, then_terminated = check_block(statement.body, current)
                else_assigned, else_terminated = check_block(statement.orelse, current)
                if then_terminated and else_terminated:
                    terminated = True
                elif then_terminated:
                    current = else_assigned
                elif else_terminated:
                    current = then_assigned
                else:
                    current = then_assigned & else_assigned
            else:
                gaps.append(f"line {getattr(statement, 'lineno', 0)}: unsupported statement")
        return current, terminated

    check_block(node.body, assigned)
    return gaps


def _function_fragment_gaps(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    if isinstance(node, ast.AsyncFunctionDef):
        return [f"line {node.lineno}: async function {node.name!r}"]
    gaps: list[str] = []
    line = getattr(node, "lineno", 0)
    if node.decorator_list:
        gaps.append(f"line {line}: decorated function {node.name!r}")
    if node.returns is not None:
        gaps.append(f"line {line}: return annotation on {node.name!r}")
    if getattr(node, "type_comment", None):
        gaps.append(f"line {line}: type comment on {node.name!r}")
    if getattr(node, "type_params", ()):
        gaps.append(f"line {line}: type parameters on {node.name!r}")
    arguments = node.args
    if arguments.vararg is not None or arguments.kwarg is not None:
        gaps.append(f"line {line}: variadic parameters on {node.name!r}")
    for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
        if argument.annotation is not None or getattr(argument, "type_comment", None):
            gaps.append(f"line {line}: annotation on parameter {argument.arg!r} in {node.name!r}")
    for default in (*arguments.defaults, *arguments.kw_defaults):
        if default is not None and not _is_constant_expr(default):
            gaps.append(f"line {line}: dynamic default expression in {node.name!r}")
    for statement in node.body:
        gap = _statement_gap(statement)
        if gap:
            gaps.append(f"{gap} in {node.name!r}")
            break
    if not gaps:
        gaps.extend(f"{gap} in {node.name!r}" for gap in _definite_assignment_gaps(node))
    return gaps


def _module_fragment_gaps(source: str, label: str = "module") -> tuple[ast.Module | None, list[str]]:
    """Certify the whole-module strict static fragment.

    Only an optional module docstring and top-level pure scalar ``def`` functions
    (no decorators, annotations, variadics, dynamic defaults, imports, classes,
    assignments, calls, attributes, subscripts, containers, or complex control
    flow) are admitted.  Anything else is reported as a conservative gap.
    """

    if not source or not source.strip():
        return None, [f"{label} source is empty"]
    tree = _parse(source)
    if tree is None:
        return None, [f"{label} source does not parse"]
    gaps: list[str] = []
    seen: set[str] = set()
    for index, statement in enumerate(tree.body):
        if (
            index == 0
            and isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            continue
        if isinstance(statement, ast.FunctionDef):
            if statement.name in seen:
                gaps.append(f"{label} line {statement.lineno}: duplicate function {statement.name!r}")
                break
            seen.add(statement.name)
            function_gaps = _function_fragment_gaps(statement)
            if function_gaps:
                gaps.extend(f"{label} {statement.name}: {gap}" for gap in function_gaps[:3])
                break
            continue
        if isinstance(statement, ast.AsyncFunctionDef):
            gaps.append(f"{label} line {statement.lineno}: async function {statement.name!r}")
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            gaps.append(f"{label} line {statement.lineno}: import statement")
        elif isinstance(statement, ast.ClassDef):
            gaps.append(f"{label} line {statement.lineno}: class definition {statement.name!r}")
        else:
            gaps.append(
                f"{label} line {getattr(statement, 'lineno', 0)}: module-level {type(statement).__name__}"
            )
        break
    return tree, gaps


def _top_level_function_spans(tree: ast.Module) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = int(getattr(statement, "lineno", 0) or 0)
            end = int(getattr(statement, "end_lineno", 0) or start)
            if start:
                spans.append((start, max(start, end)))
    return tuple(spans)


def _first_uncovered_line(
    start: int,
    end: int,
    spans: Sequence[tuple[int, int]],
    lines: Sequence[str],
) -> int | None:
    cursor = start
    for span_start, span_end in sorted(spans):
        if span_end < cursor:
            continue
        if span_start > cursor:
            stop = min(span_start - 1, end)
            for line in range(cursor, stop + 1):
                if lines[line - 1].strip():
                    return line
        cursor = max(cursor, span_end + 1)
        if cursor > end:
            return None
    for line in range(cursor, end + 1):
        if lines[line - 1].strip():
            return line
    return None


def _module_level_change_gaps(
    before: str,
    after: str,
    before_tree: ast.Module,
    after_tree: ast.Module,
) -> list[str]:
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    before_spans = _top_level_function_spans(before_tree)
    after_spans = _top_level_function_spans(after_tree)
    matcher = difflib.SequenceMatcher(a=before_lines, b=after_lines, autojunk=False)
    gaps: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i2 > i1:
            outside = _first_uncovered_line(i1 + 1, i2, before_spans, before_lines)
            if outside is not None:
                gaps.append(f"module-level change at before line {outside}")
        if j2 > j1:
            outside = _first_uncovered_line(j1 + 1, j2, after_spans, after_lines)
            if outside is not None:
                gaps.append(f"module-level change at after line {outside}")
        if len(gaps) >= _MAX_FRAGMENT_GAPS:
            break
    return gaps


def _bounded_unique(reasons: Iterable[str], limit: int = _MAX_FRAGMENT_GAPS) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for reason in reasons:
        if not reason or reason in seen:
            continue
        seen.add(reason)
        result.append(reason)
        if len(result) >= limit:
            break
    return result


def _file_fragment_gaps(changed_file: Any) -> list[str]:
    reasons: list[str] = []
    before = changed_file.before_source or ""
    after = changed_file.after_source or ""
    if not before:
        reasons.append("added file or empty before source")
    if not after:
        reasons.append("deleted file or empty after source")
    if changed_file.change in {"added", "deleted"}:
        reasons.append(f"file {changed_file.change}")
    elif changed_file.change not in {"modified", "unchanged"}:
        reasons.append(f"file change {changed_file.change}")
    before_tree: ast.Module | None = None
    after_tree: ast.Module | None = None
    if before.strip():
        before_tree, before_gaps = _module_fragment_gaps(before, "before")
        reasons.extend(before_gaps)
    elif before:
        reasons.append("before source is empty")
    if after.strip():
        after_tree, after_gaps = _module_fragment_gaps(after, "after")
        reasons.extend(after_gaps)
    elif after:
        reasons.append("after source is empty")
    if not changed_file.functions:
        reasons.append("no function slices")
    for function in changed_file.functions:
        if function.qualname == "<module>":
            reasons.append("module-only or non-function change")
            continue
        if function.change == "added":
            reasons.append(f"added function {function.qualname!r}")
        elif function.change == "deleted":
            reasons.append(f"deleted function {function.qualname!r}")
        elif function.change != "modified":
            reasons.append(f"function {function.qualname!r} change {function.change}")
        if "." in function.qualname:
            reasons.append(f"non-top-level function {function.qualname!r}")
    if before_tree is not None and after_tree is not None:
        reasons.extend(_module_level_change_gaps(before, after, before_tree, after_tree))
    return _bounded_unique(reasons)


def analyze_function_obligations(
    function: FunctionSlice,
    *,
    module_source: str | None = None,
    spec: SpecContract | None = None,
    strict_fragment: bool | None = None,
) -> tuple[Obligation, ...]:
    source = module_source if module_source is not None else function.after_source or function.before_source
    tree = _parse(source)
    subject = f"{function.path}:{function.qualname}"
    if tree is None:
        return (
            Obligation(
                kind=ObligationKind.UNDEFINED_NAME.value,
                status=Verdict.UNKNOWN,
                subject=subject,
                detail="candidate source does not parse",
            ),
        )
    entry = _flatten_functions(tree, source).get(function.qualname)
    if entry is None:
        return ()
    target = entry[0]
    if strict_fragment is None:
        if function.change != "modified" or not function.before_source or not function.after_source:
            strict_fragment = False
        else:
            _, module_gaps = _module_fragment_gaps(source, "module")
            strict_fragment = not module_gaps
    statuses = _function_statuses(target, tree, spec)
    obligations: list[Obligation] = []
    for kind, (status, detail) in statuses.items():
        if not strict_fragment and status is Verdict.PROVED:
            status = Verdict.UNKNOWN
            detail = "outside strictly certified static fragment; heuristic proof withheld: " + detail
        obligations.append(
            Obligation(
                kind=kind,
                status=status,
                subject=subject,
                detail=detail,
                validator="V0",
            )
        )
    return tuple(obligations)


def emit_obligations(delta: DeltaIR, spec: SpecContract | None = None) -> tuple[Obligation, ...]:
    """Emit the eight obligation classes for every changed file/function."""

    result: list[Obligation] = []
    extra_protected = spec.protected_paths if spec else ()
    for changed_file in delta.files:
        result.append(
            Obligation(
                kind=ObligationKind.PROTECTED_FILE_EDIT.value,
                status=(
                    Verdict.REFUTED
                    if is_protected_path(changed_file.path, extra_protected)
                    else Verdict.PROVED
                ),
                subject=changed_file.path,
                detail=(
                    "protected test/workflow path"
                    if is_protected_path(changed_file.path, extra_protected)
                    else "ordinary source path"
                ),
                validator="V0",
            )
        )
        file_gaps = _file_fragment_gaps(changed_file)
        if file_gaps:
            result.append(
                Obligation(
                    kind=_DYNAMIC_SEMANTICS_KIND,
                    status=Verdict.UNKNOWN,
                    subject=changed_file.path,
                    detail="outside strictly certified static fragment: " + "; ".join(file_gaps),
                    validator="V0",
                    evidence=tuple(file_gaps),
                )
            )
        if not changed_file.after_source:
            continue
        tree = _parse(changed_file.after_source)
        if tree is None:
            continue
        for function in changed_file.functions:
            if not function.after_source:
                continue
            result.extend(
                analyze_function_obligations(
                    function,
                    module_source=changed_file.after_source,
                    spec=spec,
                    strict_fragment=not file_gaps,
                )
            )
    return tuple(result)
