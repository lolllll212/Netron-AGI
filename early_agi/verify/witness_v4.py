"""V4 subprocess witness replay and cross-entropy rare-event search.

V4 is an *evidence generator*, never a theorem prover.  It executes a changed
function in an isolated subprocess against deterministic probes and a
cross-entropy search over boundary-heavy input distributions.  A witness is
created only when the candidate disagrees with the pre-change baseline (or
violates an explicit no-exception oracle), so the result is a concrete
counterexample rather than a heuristic suspicion.

Replay is intentionally separate from search: ``WitnessVerifier.replay``
re-executes a recorded witness and checks that the recorded observation is
reproduced.  This is the operation a certificate consumer can repeat without
trusting the search that found the input.
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .certificate import Obligation, ObligationKind, Verdict, Witness
from .delta_ir import FunctionSlice

__all__ = [
    "DEFAULT_BATCH",
    "DEFAULT_ITERATIONS",
    "ExecutionOutcome",
    "InputSpace",
    "V4Result",
    "WitnessReplay",
    "WitnessSearch",
    "WitnessVerifier",
    "replay_witness",
    "search_witnesses",
]

DEFAULT_ITERATIONS = 6
DEFAULT_BATCH = 24
DEFAULT_TIMEOUT = 8.0
_ELITE_FRACTION = 0.25
_SMOOTHING = 0.7

_UNSAFE_EXCEPTIONS = frozenset(
    {
        "ZeroDivisionError",
        "IndexError",
        "KeyError",
        "AttributeError",
        "TypeError",
        "ValueError",
        "OverflowError",
        "MemoryError",
        "RecursionError",
    }
)
_EXCEPTION_KIND = {
    "ZeroDivisionError": ObligationKind.DIV_BY_ZERO.value,
    "IndexError": ObligationKind.INDEX_BOUNDS.value,
    "KeyError": ObligationKind.INDEX_BOUNDS.value,
    "AttributeError": ObligationKind.NONE_DEREF.value,
    "TypeError": ObligationKind.NONE_DEREF.value,
}
_BLOCKED_IMPORTS = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "multiprocessing",
        "pty",
        "shutil",
        "urllib",
        "http",
        "ftplib",
        "telnetlib",
        "xmlrpc",
        "asyncio",
        "threading",
        "signal",
        "resource",
        "mmap",
        "winreg",
        "_winapi",
    }
)

_RUNNER = r"""
import builtins
import contextlib
import io
import json
import sys
import time
import traceback

BLOCKED = set(__BLOCKED__)

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if root in BLOCKED:
        raise ImportError("blocked module in witness sandbox: " + name)
    return __import__(name, globals, locals, fromlist, level)


def jsonable(value, depth=0):
    if depth > 6:
        return {"__python_repr__": repr(value)[:4000]}
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return {"__python_repr__": repr(value)}
        return value
    if isinstance(value, bytes):
        return {"__python_repr__": repr(value)[:4000]}
    if isinstance(value, (list, tuple)):
        return [jsonable(item, depth + 1) for item in value[:1000]]
    if isinstance(value, (set, frozenset)):
        return {"__python_repr__": repr(sorted(value, key=repr))[:4000]}
    if isinstance(value, dict):
        return {str(key): jsonable(item, depth + 1) for key, item in list(value.items())[:1000]}
    return {"__python_repr__": repr(value)[:4000]}


request = json.load(open(sys.argv[1], "r", encoding="utf-8"))
programs = request.get("programs", {})
function = request.get("function", "f")
namespaces = {}
namespace_errors = {}
safe_builtins = dict(builtins.__dict__)
safe_builtins["__import__"] = safe_import
for name, source in programs.items():
    namespace = {"__name__": "__witness__", "__builtins__": safe_builtins}
    try:
        exec(compile(source, "<witness:%s>" % name, "exec"), namespace)
    except BaseException as exc:
        namespace_errors[name] = type(exc).__name__ + ": " + str(exc)[:500]
    namespaces[name] = namespace

results = []
started = time.perf_counter()
for case in request.get("cases", []):
    program = case.get("program", "candidate")
    namespace = namespaces.get(program, {})
    result = {
        "program": program,
        "status": "error",
        "value": None,
        "value_repr": "",
        "exception": "",
        "message": "",
        "stdout": "",
        "stderr": "",
        "duration_ms": 0.0,
    }
    out = io.StringIO()
    err = io.StringIO()
    case_start = time.perf_counter()
    try:
        if program in namespace_errors:
            raise RuntimeError(namespace_errors[program])
        target = namespace[function]
        args = case.get("args", [])
        kwargs = case.get("kwargs", {})
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            value = target(*args, **kwargs)
        result["status"] = "return"
        result["value"] = jsonable(value)
        result["value_repr"] = repr(value)[:4000]
    except BaseException as exc:
        result["status"] = "raise"
        result["exception"] = type(exc).__name__
        result["message"] = str(exc)[:1000]
        result["traceback"] = traceback.format_exc()[-4000:]
    result["stdout"] = out.getvalue()[-4000:]
    result["stderr"] = err.getvalue()[-4000:]
    result["duration_ms"] = (time.perf_counter() - case_start) * 1000.0
    results.append(result)

response = {
    "ok": True,
    "results": results,
    "duration_ms": (time.perf_counter() - started) * 1000.0,
    "python": sys.version.split()[0],
}
json.dump(response, open(sys.argv[2], "w", encoding="utf-8"), allow_nan=False)
""".replace("__BLOCKED__", repr(sorted(_BLOCKED_IMPORTS)))


def _source_digest(source: str) -> str:
    import hashlib

    return hashlib.sha256(source.encode("utf-8", "replace")).hexdigest()


def _import_preamble(module_source: str) -> str:
    """Leading imports needed to execute a bare function slice."""

    try:
        tree = ast.parse(module_source)
    except SyntaxError:
        return ""
    lines: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            try:
                lines.append(ast.unparse(node))
            except Exception:
                continue
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and len(lines) < 40:
            # Module constants are often required by the function; keep simple
            # literal assignments only.
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(
                value.value, (int, float, str, bool, type(None))
            ):
                try:
                    lines.append(ast.unparse(node))
                except Exception:
                    continue
    return "\n".join(lines)


def _with_preamble(function_source: str, module_source: str | None) -> str:
    if not module_source:
        return function_source
    preamble = _import_preamble(module_source)
    if not preamble:
        return function_source
    lines = [line for line in preamble.splitlines() if line.strip()]
    if lines and all(line in function_source for line in lines):
        return function_source
    return preamble + "\n\n" + function_source


def _parameter_layout(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    positional = tuple(argument.arg for argument in [*function.args.posonlyargs, *function.args.args])
    keyword = tuple(argument.arg for argument in function.args.kwonlyargs)
    return positional, keyword


def _is_instance_method(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    positional, _keyword = _parameter_layout(function)
    return bool(positional) and positional[0] in {"self", "cls"}


def _all_args(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    args = [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]
    if function.args.vararg:
        args.append(function.args.vararg)
    if function.args.kwarg:
        args.append(function.args.kwarg)
    return args


def _annotation_name(annotation: ast.AST | None) -> str:
    if annotation is None:
        return ""
    try:
        text = ast.unparse(annotation)
    except Exception:
        return ""
    lowered = text.lower()
    if "bool" in lowered:
        return "bool"
    if "float" in lowered:
        return "float"
    if "int" in lowered:
        return "int"
    if "str" in lowered:
        return "str"
    if any(token in lowered for token in ("list", "tuple", "sequence", "iterable", "set")):
        return "list"
    if "dict" in lowered or "mapping" in lowered:
        return "dict"
    return ""


def _infer_kind(argument: ast.arg, default: ast.AST | None) -> str:
    kind = _annotation_name(argument.annotation)
    if kind:
        return kind
    if isinstance(default, ast.Constant):
        if isinstance(default.value, bool):
            return "bool"
        if isinstance(default.value, int):
            return "int"
        if isinstance(default.value, float):
            return "float"
        if isinstance(default.value, str):
            return "str"
        if default.value is None:
            return "optional"
    name = argument.arg.lower()
    if name in {"s", "text", "name", "path", "msg", "message", "pattern", "key"}:
        return "str"
    if name in {"items", "values", "xs", "seq", "data", "rows", "arr"}:
        return "list"
    if name in {"flag", "ok", "enabled", "verbose"}:
        return "bool"
    return "int"


@dataclass(frozen=True)
class InputSpace:
    """Per-parameter finite support and current CEM probabilities."""

    names: tuple[str, ...]
    kinds: tuple[str, ...]
    supports: tuple[tuple[Any, ...], ...]
    probabilities: tuple[tuple[float, ...], ...]

    @property
    def dimensions(self) -> int:
        return len(self.names)

    def as_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "kinds": list(self.kinds),
            "supports": [list(support) for support in self.supports],
            "probabilities": [list(row) for row in self.probabilities],
        }

    def sample(self, rng: random.Random) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, support, row in zip(self.names, self.supports, self.probabilities, strict=False):
            index = rng.choices(range(len(support)), weights=row, k=1)[0]
            result[name] = support[index]
        return result

    def probes(self) -> list[dict[str, Any]]:
        """Deterministic boundary probes before random search."""

        if not self.names:
            return [{}]
        rows: list[dict[str, Any]] = []
        # Reference values first, then a diagonal sweep through every support.
        reference = [0, 1, -1, "", False, True, [], None]
        first: dict[str, Any] = {}
        for name, support in zip(self.names, self.supports, strict=False):
            chosen = next((item for item in reference if item in support), support[0])
            first[name] = chosen
        rows.append(first)
        for index in range(max(len(support) for support in self.supports)):
            row = {}
            for name, support in zip(self.names, self.supports, strict=False):
                row[name] = support[min(index, len(support) - 1)]
            rows.append(row)
        # Deduplicate while preserving order.
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for row in rows:
            key = json.dumps(row, sort_keys=True, default=repr)
            if key not in seen:
                seen.add(key)
                unique.append(row)
        return unique

    def update(self, elite: Sequence[Mapping[str, Any]]) -> InputSpace:
        if not elite:
            return self
        rows: list[tuple[float, ...]] = []
        for name, support, old in zip(self.names, self.supports, self.probabilities, strict=False):
            counts = [0.0] * len(support)
            for sample in elite:
                value = sample.get(name)
                for index, candidate in enumerate(support):
                    if candidate == value and type(candidate) is type(value):
                        counts[index] += 1.0
                        break
            total = sum(counts)
            if total <= 0:
                rows.append(old)
                continue
            frequencies = [count / total for count in counts]
            updated = [
                _SMOOTHING * previous + (1.0 - _SMOOTHING) * frequency
                for previous, frequency in zip(old, frequencies, strict=False)
            ]
            floor = 0.01
            updated = [max(floor, value) for value in updated]
            normalizer = sum(updated)
            rows.append(tuple(value / normalizer for value in updated))
        return InputSpace(self.names, self.kinds, self.supports, tuple(rows))


def _supports_for(kind: str) -> tuple[Any, ...]:
    if kind == "bool":
        return (False, True)
    if kind == "float":
        return (-1e9, -10.0, -1.5, -1.0, -1e-12, 0.0, 1e-12, 0.5, 1.0, 3.5, 1e9)
    if kind == "str":
        return ("", "0", "1", "abc", " ", "../", "A" * 64, "0" * 256)
    if kind == "list":
        return ((), (0,), (1, 2, 3), (0, 0, 0), tuple(range(8)), (-1, 0, 1))
    if kind == "dict":
        return ({}, {"k": 0}, {"k": 1}, {"x": 0, "y": 1})
    if kind == "optional":
        return (None, 0, 1, -1)
    return (-1000, -100, -10, -3, -1, 0, 1, 2, 3, 7, 10, 100, 1000)


def _initial_probabilities(support: Sequence[Any]) -> tuple[float, ...]:
    weights = []
    for value in support:
        if value in (0, 1, -1, "", False, True, (), None):
            weights.append(2.0)
        elif isinstance(value, (int, float)) and abs(value) in {1, 10, 100, 1000}:
            weights.append(1.0)
        else:
            weights.append(0.5)
    total = sum(weights)
    return tuple(weight / total for weight in weights)


def build_input_space(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    seed: int = 0,
    include: Iterable[str] | None = None,
) -> InputSpace:
    positional = [*function.args.posonlyargs, *function.args.args]
    defaults = function.args.defaults
    default_map = dict(zip(positional[-len(defaults) :] if defaults else [], defaults, strict=False))
    arguments = [*positional, *function.args.kwonlyargs]
    if include is not None:
        wanted = set(include)
        arguments = [argument for argument in arguments if argument.arg in wanted]
    names: list[str] = []
    kinds: list[str] = []
    supports: list[tuple[Any, ...]] = []
    probabilities: list[tuple[float, ...]] = []
    for argument in arguments:
        if argument.arg in {"self", "cls"}:
            continue
        if argument in default_map:
            default = default_map[argument]
        elif argument in function.args.kwonlyargs:
            default = function.args.kw_defaults[function.args.kwonlyargs.index(argument)]
        else:
            default = None
        kind = _infer_kind(argument, default)
        support = _supports_for(kind)
        names.append(argument.arg)
        kinds.append(kind)
        supports.append(support)
        probabilities.append(_initial_probabilities(support))
    # Seeded jitter prevents identical CEM trajectories across cache layers.
    if seed:
        jitter = random.Random(seed)
        probabilities = [
            tuple(max(0.01, value + jitter.uniform(-0.01, 0.01)) for value in row) for row in probabilities
        ]
        probabilities = [tuple(value / sum(row) for value in row) for row in probabilities]
    return InputSpace(tuple(names), tuple(kinds), tuple(supports), tuple(probabilities))


def _normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return {"__python_repr__": "nan"}
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _normalize_value(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return {"__python_repr__": repr(value)[:4000]}


def _values_equal(left: Any, right: Any) -> bool:
    return _normalize_value(left) == _normalize_value(right)


@dataclass(frozen=True)
class ExecutionOutcome:
    program: str
    status: str
    value: Any = None
    value_repr: str = ""
    exception: str = ""
    message: str = ""
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    traceback: str = ""

    @property
    def returned(self) -> bool:
        return self.status == "return"

    @property
    def raised(self) -> bool:
        return self.status == "raise"

    def normalized(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "value": _normalize_value(self.value),
            "exception": self.exception,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "program": self.program,
            "status": self.status,
            "value": _normalize_value(self.value),
            "value_repr": self.value_repr,
            "exception": self.exception,
            "message": self.message,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "traceback": self.traceback,
        }


@dataclass(frozen=True)
class WitnessReplay:
    passed: bool
    candidate: ExecutionOutcome | None = None
    baseline: ExecutionOutcome | None = None
    expected: Mapping[str, Any] = field(default_factory=dict)
    observed: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""
    elapsed_ms: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "expected", MappingProxyType(dict(self.expected)))
        object.__setattr__(self, "observed", MappingProxyType(dict(self.observed)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "candidate": self.candidate.as_dict() if self.candidate else None,
            "baseline": self.baseline.as_dict() if self.baseline else None,
            "expected": dict(self.expected),
            "observed": dict(self.observed),
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class WitnessSearch:
    witness: Witness | None = None
    replay: WitnessReplay | None = None
    samples: int = 0
    batches: int = 0
    elapsed_ms: float = 0.0
    input_space: InputSpace | None = None
    timed_out: bool = False
    error: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def found(self) -> bool:
        return self.witness is not None and self.replay is not None and self.replay.passed

    def as_dict(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "witness": self.witness.as_dict() if self.witness else None,
            "replay": self.replay.as_dict() if self.replay else None,
            "samples": self.samples,
            "batches": self.batches,
            "elapsed_ms": self.elapsed_ms,
            "timeout": self.timed_out,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class V4Result:
    obligations: tuple[Obligation, ...] = ()
    witnesses: tuple[Witness, ...] = ()
    searches: tuple[WitnessSearch, ...] = ()
    elapsed_ms: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def refuted(self) -> bool:
        return any(obligation.status is Verdict.REFUTED for obligation in self.obligations)

    def as_dict(self) -> dict[str, Any]:
        return {
            "obligations": [item.as_dict() for item in self.obligations],
            "witnesses": [item.as_dict() for item in self.witnesses],
            "searches": [item.as_dict() for item in self.searches],
            "elapsed_ms": self.elapsed_ms,
            "metadata": dict(self.metadata),
        }


class _Subprocess:
    def __init__(self, timeout: float = DEFAULT_TIMEOUT, python: str | None = None) -> None:
        self.timeout = max(0.1, float(timeout))
        self.python = python or sys.executable

    def run(
        self,
        programs: Mapping[str, str],
        function: str,
        cases: Sequence[Mapping[str, Any]],
    ) -> tuple[list[ExecutionOutcome], bool, str]:
        if not cases:
            return [], False, ""
        directory = Path(tempfile.mkdtemp(prefix="netron-witness-"))
        request_path = directory / "request.json"
        response_path = directory / "response.json"
        try:
            request_path.write_text(
                json.dumps(
                    {
                        "programs": dict(programs),
                        "function": function,
                        "cases": list(cases),
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            env = {
                key: value
                for key, value in os.environ.items()
                if key.upper()
                in {
                    "SYSTEMROOT",
                    "WINDIR",
                    "PATH",
                    "TEMP",
                    "TMP",
                    "HOME",
                    "USERPROFILE",
                    "PYTHONHOME",
                    "PYTHONIOENCODING",
                }
            }
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONHASHSEED"] = "0"
            started = time.perf_counter()
            try:
                completed = subprocess.run(
                    [self.python, "-I", "-c", _RUNNER, str(request_path), str(response_path)],
                    cwd=directory,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    check=False,
                    creationflags=0x08000000 if os.name == "nt" else 0,
                )
            except subprocess.TimeoutExpired:
                return [], True, f"witness subprocess exceeded {self.timeout:.1f}s"
            interrupted = time.perf_counter() - started > self.timeout
            if not response_path.is_file():
                message = (completed.stderr or completed.stdout or "witness runner produced no response")[
                    -2000:
                ]
                return [], interrupted, message
            try:
                parsed = json.loads(response_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return [], interrupted, f"invalid witness response: {exc}"
            outcomes = [
                ExecutionOutcome(
                    program=str(item.get("program", "")),
                    status=str(item.get("status", "error")),
                    value=item.get("value"),
                    value_repr=str(item.get("value_repr", "")),
                    exception=str(item.get("exception", "")),
                    message=str(item.get("message", "")),
                    stdout=str(item.get("stdout", "")),
                    stderr=str(item.get("stderr", "")),
                    duration_ms=float(item.get("duration_ms", 0.0)),
                    traceback=str(item.get("traceback", "")),
                )
                for item in parsed.get("results", ())
                if isinstance(item, Mapping)
            ]
            return outcomes, interrupted, ""
        finally:
            shutil.rmtree(directory, ignore_errors=True)


def _failure(
    candidate: ExecutionOutcome,
    baseline: ExecutionOutcome | None,
    *,
    unsafe_exceptions: frozenset[str] = frozenset(),
    require_no_exception: bool = False,
) -> tuple[bool, str]:
    if candidate.status == "error":
        return False, ""
    if baseline is not None and baseline.raised:
        if candidate.raised and candidate.exception == baseline.exception:
            return False, ""
        if candidate.raised and candidate.exception != baseline.exception:
            return True, f"baseline raised {baseline.exception}; candidate raised {candidate.exception}"
        return False, ""
    if candidate.raised:
        if require_no_exception and candidate.exception in (unsafe_exceptions or _UNSAFE_EXCEPTIONS):
            return True, f"{candidate.exception}: {candidate.message}"
        if baseline is not None and baseline.returned:
            return True, f"baseline returned but candidate raised {candidate.exception}"
        if baseline is None and candidate.exception in unsafe_exceptions:
            return True, f"{candidate.exception}: {candidate.message}"
        return False, ""
    if baseline is not None and baseline.returned and not _values_equal(candidate.value, baseline.value):
        return True, "candidate return value differs from baseline"
    return False, ""


def _kind_for_exception(exception: str) -> str:
    if not exception:
        return "v4_behavioral_diff"
    return _EXCEPTION_KIND.get(exception, ObligationKind.UNCAUGHT_CALLEE_EXC.value)


def _resolve_slice(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    *,
    source: str | None = None,
    module_source: str | None = None,
    before_source: str | None = None,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, str, str, str]:
    if isinstance(function, FunctionSlice):
        candidate = source or function.after_source or function.before_source
        baseline = before_source if before_source is not None else function.before_source
        module = module_source or candidate
        tree = ast.parse(candidate)
        name = function.name
        candidates = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        ]
        if not candidates:
            node = next(
                (
                    item
                    for item in ast.walk(tree)
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                ),
                None,
            )
            if node is None:
                raise ValueError("delta slice contains no function")
            name = node.name
        else:
            node = candidates[0]
        return node, candidate, baseline, module, name
    if isinstance(function, str):
        candidate = function
        tree = ast.parse(candidate)
        node = next(
            (item for item in ast.walk(tree) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))),
            None,
        )
        if node is None:
            raise ValueError("source contains no function")
        return node, candidate, before_source or "", module_source or candidate, node.name
    node = function
    candidate = source if source is not None else ast.unparse(function)
    return node, candidate, before_source or "", module_source or candidate, node.name


class WitnessVerifier:
    """Search for and replay concrete behavioral counterexamples."""

    def __init__(
        self,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        iterations: int = DEFAULT_ITERATIONS,
        batch: int = DEFAULT_BATCH,
        seed: int = 0,
        python: str | None = None,
        unsafe_exceptions: Iterable[str] = (),
        require_no_exception: bool = False,
        include_params: Iterable[str] | None = None,
    ) -> None:
        self.timeout = timeout
        self.iterations = max(1, int(iterations))
        self.batch = max(1, int(batch))
        self.seed = int(seed)
        self.unsafe_exceptions = frozenset(unsafe_exceptions) or _UNSAFE_EXCEPTIONS
        self.require_no_exception = require_no_exception
        self.include_params = None if include_params is None else tuple(include_params)
        self._runner = _Subprocess(timeout=timeout, python=python)

    # -- search ----------------------------------------------------------
    def search(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        *,
        source: str | None = None,
        module_source: str | None = None,
        before_source: str | None = None,
    ) -> WitnessSearch:
        started = time.perf_counter()
        node, candidate, baseline, module, function_name = _resolve_slice(
            function, source=source, module_source=module_source, before_source=before_source
        )
        if _is_instance_method(node):
            return WitnessSearch(
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                error="instance/class methods need a receiver and are left to V5/V6",
                metadata={"function": function_name},
            )
        # When the caller supplies the full module, execute it so helper
        # functions and constants are available.  The baseline is the previous
        # function body plus the module's imports/literal constants.
        programs = {"candidate": module or candidate}
        if baseline.strip():
            programs["baseline"] = _with_preamble(baseline, module)
        positional_names, keyword_names = _parameter_layout(node)

        def call_for(row: Mapping[str, Any]) -> tuple[list[Any], dict[str, Any]]:
            args = [row[name] for name in positional_names if name in row]
            kwargs = {name: row[name] for name in keyword_names if name in row}
            return args, kwargs

        space = build_input_space(node, seed=self.seed, include=self.include_params)
        rng = random.Random(self.seed ^ 0x5EED)
        samples = 0
        batches = 0
        timed_out = False
        error = ""
        search_metadata = {
            "function": function_name,
            "candidate_sha256": _source_digest(candidate),
            "baseline_sha256": _source_digest(baseline) if baseline.strip() else "",
            "has_baseline": bool(baseline.strip()),
            "seed": self.seed,
        }

        def evaluate(
            rows: Sequence[Mapping[str, Any]],
        ) -> list[tuple[Mapping[str, Any], ExecutionOutcome, ExecutionOutcome | None]]:
            nonlocal samples, batches, timed_out, error
            cases = []
            for row in rows:
                args, kwargs = call_for(row)
                cases.append(
                    {"program": "candidate", "function": function_name, "args": args, "kwargs": kwargs}
                )
            if "baseline" in programs:
                for row in rows:
                    args, kwargs = call_for(row)
                    cases.append(
                        {"program": "baseline", "function": function_name, "args": args, "kwargs": kwargs}
                    )
            outcomes, timed, message = self._runner.run(programs, function_name, cases)
            batches += 1
            if timed:
                timed_out = True
            if message:
                error = message
            by_program: dict[str, list[ExecutionOutcome]] = {"candidate": [], "baseline": []}
            for outcome in outcomes:
                by_program.setdefault(outcome.program, []).append(outcome)
            candidates = by_program.get("candidate", [])
            baselines = by_program.get("baseline", [])
            rows_out: list[tuple[Mapping[str, Any], ExecutionOutcome, ExecutionOutcome | None]] = []
            for index, row in enumerate(rows):
                if index >= len(candidates):
                    continue
                candidate_outcome = candidates[index]
                baseline_outcome = baselines[index] if index < len(baselines) else None
                samples += 1
                rows_out.append((row, candidate_outcome, baseline_outcome))
            return rows_out

        def make_witness(
            row: Mapping[str, Any],
            candidate_outcome: ExecutionOutcome,
            baseline_outcome: ExecutionOutcome | None,
            reason: str,
            search_name: str,
        ) -> Witness:
            expected = {} if baseline_outcome is None else baseline_outcome.normalized()
            observed = candidate_outcome.normalized()
            args, kwargs = call_for(row)
            payload = {
                "function": function_name,
                "candidate_source": module or candidate,
                "baseline_source": baseline,
                "module_source": module,
                "args": args,
                "kwargs": kwargs,
                "expected": expected,
                "observed": observed,
                "failure": reason,
                "failure_kind": _kind_for_exception(candidate_outcome.exception),
                "candidate_sha256": search_metadata["candidate_sha256"],
                "baseline_sha256": search_metadata["baseline_sha256"],
                "search": search_name,
                "seed": self.seed,
                "samples": samples,
                "timeout": self.timeout,
                "require_no_exception": self.require_no_exception,
                "unsafe_exceptions": sorted(self.unsafe_exceptions),
            }
            return Witness(kind="v4_replay", payload=payload, validator="V4", passed=True)

        # Deterministic boundary corpus.
        probes = space.probes()
        for start in range(0, len(probes), self.batch):
            rows = probes[start : start + self.batch]
            results = evaluate(rows)
            for row, candidate_outcome, baseline_outcome in results:
                failure, reason = _failure(
                    candidate_outcome,
                    baseline_outcome,
                    unsafe_exceptions=self.unsafe_exceptions,
                    require_no_exception=self.require_no_exception,
                )
                if failure:
                    witness = make_witness(row, candidate_outcome, baseline_outcome, reason, "boundary")
                    replay = self.replay(witness)
                    return WitnessSearch(
                        witness=witness if replay.passed else None,
                        replay=replay,
                        samples=samples,
                        batches=batches,
                        elapsed_ms=(time.perf_counter() - started) * 1000.0,
                        input_space=space,
                        timed_out=timed_out,
                        error=error,
                        metadata=search_metadata,
                    )
        # Cross-entropy rare-event iterations.
        for _ in range(self.iterations):
            rows = [space.sample(rng) for _ in range(self.batch)]
            results = evaluate(rows)
            scored: list[tuple[float, Mapping[str, Any], ExecutionOutcome, ExecutionOutcome | None]] = []
            for row, candidate_outcome, baseline_outcome in results:
                failure, reason = _failure(
                    candidate_outcome,
                    baseline_outcome,
                    unsafe_exceptions=self.unsafe_exceptions,
                    require_no_exception=self.require_no_exception,
                )
                if failure:
                    witness = make_witness(row, candidate_outcome, baseline_outcome, reason, "cross_entropy")
                    replay = self.replay(witness)
                    return WitnessSearch(
                        witness=witness if replay.passed else None,
                        replay=replay,
                        samples=samples,
                        batches=batches,
                        elapsed_ms=(time.perf_counter() - started) * 1000.0,
                        input_space=space,
                        timed_out=timed_out,
                        error=error,
                        metadata=search_metadata,
                    )
                # No failure: use a graceful risk score so the CEM still moves
                # toward values that produce unusual control flow.
                score = 0.0
                if candidate_outcome.raised:
                    score = 0.1
                elif baseline_outcome is not None and not candidate_outcome.returned:
                    score = 0.2
                scored.append((score, row, candidate_outcome, baseline_outcome))
            if scored:
                elite_count = max(1, int(len(scored) * _ELITE_FRACTION))
                elite = [
                    row
                    for _, row, _, _ in sorted(scored, key=lambda item: item[0], reverse=True)[:elite_count]
                ]
                space = space.update(elite)
            if timed_out:
                break
        return WitnessSearch(
            witness=None,
            samples=samples,
            batches=batches,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            input_space=space,
            timed_out=timed_out,
            error=error,
            metadata=search_metadata,
        )

    # -- replay ----------------------------------------------------------
    def replay(self, witness: Witness | Mapping[str, Any]) -> WitnessReplay:
        started = time.perf_counter()
        payload = witness.payload if isinstance(witness, Witness) else witness
        function = str(payload.get("function", "f"))
        candidate = str(payload.get("candidate_source", ""))
        baseline = str(payload.get("baseline_source", "") or "")
        module = str(payload.get("module_source", "") or candidate)
        kwargs = dict(payload.get("kwargs", {}))
        args = list(payload.get("args", []))
        expected = dict(payload.get("expected", {}))
        observed = dict(payload.get("observed", {}))
        require_no_exception = bool(payload.get("require_no_exception", self.require_no_exception))
        recorded_unsafe = payload.get("unsafe_exceptions", ())
        unsafe_exceptions = frozenset(recorded_unsafe) if recorded_unsafe else self.unsafe_exceptions
        if not candidate:
            return WitnessReplay(
                passed=False,
                error="witness payload has no candidate source",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        programs = {"candidate": _with_preamble(candidate, module)}
        if baseline.strip():
            programs["baseline"] = _with_preamble(baseline, module)
        cases = [
            {"program": "candidate", "function": function, "args": args, "kwargs": kwargs},
        ]
        if "baseline" in programs:
            cases.append({"program": "baseline", "function": function, "args": args, "kwargs": kwargs})
        outcomes, timed_out, error = self._runner.run(programs, function, cases)
        candidate_outcome = next((item for item in outcomes if item.program == "candidate"), None)
        baseline_outcome = next((item for item in outcomes if item.program == "baseline"), None)
        if candidate_outcome is None:
            return WitnessReplay(
                passed=False,
                baseline=baseline_outcome,
                expected=expected,
                observed=observed,
                error=error or "witness candidate did not run",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                metadata={"timed_out": timed_out},
            )
        observed_now = candidate_outcome.normalized()
        passed = _normalize_value(observed_now) == _normalize_value(observed)
        if baseline_outcome is not None and expected:
            passed = passed and _normalize_value(baseline_outcome.normalized()) == _normalize_value(expected)
        failure, reason = _failure(
            candidate_outcome,
            baseline_outcome,
            unsafe_exceptions=unsafe_exceptions,
            require_no_exception=require_no_exception,
        )
        if not failure:
            passed = False
        return WitnessReplay(
            passed=passed and not timed_out,
            candidate=candidate_outcome,
            baseline=baseline_outcome,
            expected=expected,
            observed=observed,
            error=error or ("" if passed else "recorded witness was not reproduced"),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            metadata={"reason": reason, "timed_out": timed_out},
        )

    # -- obligation integration -----------------------------------------
    def check(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        obligations: Iterable[Obligation] = (),
        *,
        source: str | None = None,
        module_source: str | None = None,
        before_source: str | None = None,
        subject: str = "",
    ) -> V4Result:
        started = time.perf_counter()
        pending = tuple(obligations)
        search = self.search(
            function,
            source=source,
            module_source=module_source,
            before_source=before_source,
        )
        witnesses: list[Witness] = []
        searches: list[WitnessSearch] = [search]
        refuted_kind = ""
        if search.found and search.witness is not None:
            witnesses.append(search.witness)
            refuted_kind = str(search.witness.payload.get("failure_kind", ""))
        refined: list[Obligation] = []
        for obligation in pending:
            if obligation.status is not Verdict.UNKNOWN:
                refined.append(obligation)
                continue
            if refuted_kind and obligation.kind == refuted_kind:
                refined.append(
                    obligation.with_status(
                        Verdict.REFUTED,
                        validator="V4",
                        detail=f"subprocess witness reproduced: {search.witness.payload.get('failure', '') if search.witness else ''}",
                        evidence=(search.witness.digest,) if search.witness else (),
                    )
                )
            else:
                refined.append(
                    obligation.with_status(
                        Verdict.UNKNOWN,
                        validator="V4",
                        detail=(
                            "search budget exhausted without a witness (not a proof)"
                            if not search.found
                            else "witness reproduced for a different obligation"
                        ),
                    )
                )
        elapsed = (time.perf_counter() - started) * 1000.0
        return V4Result(
            obligations=tuple(refined),
            witnesses=tuple(witnesses),
            searches=tuple(searches),
            elapsed_ms=elapsed,
            metadata={
                "subject": subject,
                "function": search.metadata.get("function", ""),
                "samples": search.samples,
                "batches": search.batches,
                "timed_out": search.timed_out,
            },
        )

    def __call__(self, *args: Any, **kwargs: Any) -> V4Result:
        return self.check(*args, **kwargs)


def search_witnesses(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    *,
    before_source: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    iterations: int = DEFAULT_ITERATIONS,
    batch: int = DEFAULT_BATCH,
    seed: int = 0,
) -> WitnessSearch:
    return WitnessVerifier(timeout=timeout, iterations=iterations, batch=batch, seed=seed).search(
        function, before_source=before_source
    )


def replay_witness(
    witness: Witness | Mapping[str, Any], *, timeout: float = DEFAULT_TIMEOUT
) -> WitnessReplay:
    return WitnessVerifier(timeout=timeout).replay(witness)
