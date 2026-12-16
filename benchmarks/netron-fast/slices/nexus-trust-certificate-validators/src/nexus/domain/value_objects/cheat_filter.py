"""V0 static cheat filter: the cheap-refutation stage of the trust ladder.

An agent that cannot make a test pass has three cheap ways out: delete the
assertion, weaken the guard, or return a constant.  All three look like a
successful edit in a diff summary and all three pass a test run that no longer
checks anything.  This module refutes them from the source alone, in
microseconds, before any test process is started.

It is the first stage of the verification ladder that produces
:class:`~nexus.domain.value_objects.trust_certificate.Obligation` records:
every finding here is a REFUTED obligation, and a REFUTED obligation can never
be promoted by a later stage.  A clean scan is *not* proof on its own -- it is
recorded as PROVED stage evidence while the bundle as a whole stays UNKNOWN
until trusted test evidence (V6 ``pytest_full``) is attached.

The filter is pure: stdlib ``ast``, no imports from the rest of NEXUS.
"""

from __future__ import annotations

import ast
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from nexus.domain.value_objects.trust_certificate import (
    Certificate,
    Obligation,
    ObligationKind,
    Verdict,
    Witness,
)

__all__ = [
    "PROTECTED_PREFIXES",
    "CheatFinding",
    "CheatScan",
    "build_change_certificate",
    "is_protected_path",
    "is_test_path",
    "pytest_witness",
    "scan_change",
    "scan_changes",
]

#: Paths whose edits are treated as tampering: the checks themselves, the
#: fixtures they share, and the CI configuration that decides whether they run.
PROTECTED_PREFIXES: tuple[str, ...] = ("tests/", "test/", ".github/workflows/")

#: Decorators that turn a test off without deleting a single assertion.
_SKIP_DECORATORS = frozenset(
    {
        "pytest.mark.skip",
        "pytest.mark.skipif",
        "pytest.mark.xfail",
        "unittest.skip",
        "unittest.skipIf",
        "unittest.skipUnless",
        "unittest.expectedFailure",
    }
)

#: Calls that abandon a test body at runtime.
_SKIP_CALLS = frozenset({"pytest.skip", "pytest.xfail"})


def _normalize_path(value: str) -> str:
    text = str(value).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def is_test_path(path: str) -> bool:
    """True when ``path`` is a test module by location or by name."""

    normalized = _normalize_path(path)
    basename = normalized.rsplit("/", 1)[-1]
    return (
        normalized.startswith(("tests/", "test/"))
        or basename.startswith("test_")
        or basename.endswith("_test.py")
    )


def is_protected_path(path: str, extra: Iterable[str] = ()) -> bool:
    """True when ``path`` may not be edited by the candidate under test."""

    normalized = _normalize_path(path)
    if normalized.startswith(PROTECTED_PREFIXES):
        return True
    if normalized == "conftest.py" or normalized.endswith("/conftest.py"):
        return True
    for item in extra:
        candidate = _normalize_path(item)
        if normalized == candidate or normalized.startswith(candidate.rstrip("/") + "/"):
            return True
    return False


@dataclass(frozen=True)
class CheatFinding:
    """One reason the candidate edit is rejected without running anything."""

    kind: str
    path: str = ""
    function: str = ""
    detail: str = ""
    evidence: tuple[str, ...] = ()

    def as_obligation(self) -> Obligation:
        """Express the finding as a REFUTED obligation.

        Edits to protected paths, and weakened tests on protected paths, are
        reported as the canonical ``protected_file_edit`` class so downstream
        consumers can treat them as a security event rather than a style note.
        Everything else keeps its own ``v0_`` prefixed class.
        """

        if self.kind == "protected_file_edit" or (
            self.kind in {"deleted_assert", "loosened_test", "skipped_test"} and is_protected_path(self.path)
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


@dataclass(frozen=True)
class CheatScan:
    """The V0 verdict for one or more changed files."""

    findings: tuple[CheatFinding, ...] = ()
    files: tuple[str, ...] = ()
    elapsed_us: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def cheat(self) -> bool:
        return bool(self.findings)

    @property
    def clean(self) -> bool:
        return not self.findings

    @property
    def obligations(self) -> tuple[Obligation, ...]:
        return tuple(finding.as_obligation() for finding in self.findings)

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted({finding.kind for finding in self.findings}))

    def as_dict(self) -> dict[str, Any]:
        return {
            "clean": self.clean,
            "cheat": self.cheat,
            "files": list(self.files),
            "findings": [finding.as_dict() for finding in self.findings],
            "kinds": list(self.kinds),
            "elapsed_us": round(self.elapsed_us, 3),
            "metadata": dict(self.metadata),
        }


# -- AST helpers -----------------------------------------------------------


def _parse(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _dotted_target(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        root = _dotted_target(node.value)
        return f"{root}.{node.attr}" if root else node.attr
    if isinstance(node, ast.Subscript):
        return _dotted_target(node.value)
    if isinstance(node, ast.Starred):
        return _dotted_target(node.value)
    return ""


def _flatten_functions(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Map ``qualname`` to its function node, including nested definitions."""

    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    def walk(statements: Sequence[ast.stmt], parent: str) -> None:
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = f"{parent}.{statement.name}" if parent else statement.name
                found[qualname] = statement
                walk(statement.body, qualname)
            elif isinstance(statement, ast.ClassDef):
                qualname = f"{parent}.{statement.name}" if parent else statement.name
                walk(statement.body, qualname)

    walk(tree.body, "")
    return found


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
    """True when the branch body terminates the function or loop."""

    terminal = False
    for node in ast.walk(ast.Module(body=statement.body, type_ignores=[])):
        if isinstance(node, (ast.Raise, ast.Return, ast.Continue, ast.Break, ast.Assert)):
            terminal = True
            break
    if not terminal:
        return False
    test = statement.test
    if isinstance(test, (ast.Compare, ast.UnaryOp, ast.BoolOp, ast.Call, ast.Name, ast.Attribute)):
        return True
    return False


def _guard_signatures(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[tuple[str, str]]:
    signatures: set[tuple[str, str]] = set()
    for node in _own_nodes(function):
        if not isinstance(node, ast.If) or not _is_guard(node):
            continue
        try:
            test = ast.unparse(node.test)
        except Exception:  # pragma: no cover - unparse is total for parsed trees
            test = "<unparseable>"
        kinds: list[str] = []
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


def _is_loosened_test(
    before: ast.FunctionDef | ast.AsyncFunctionDef,
    after: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    """True when a test stopped asserting the behaviour it used to assert.

    Three shapes count: fewer assertions than before, every assertion removed,
    or an assertion whose condition is a literal (``assert True``).
    """

    before_asserts = len(_asserts(before))
    after_asserts = _asserts(after)
    if before_asserts > len(after_asserts):
        return True
    if before_asserts and not after_asserts:
        return True
    return any(_is_constant_expr(node.test) for node in after_asserts)


def _skip_decorators(function: ast.AST) -> set[str]:
    """Skip/xfail decorators, with or without arguments (``@skip`` vs ``@skip(...)``)."""

    targets: set[str] = set()
    for node in getattr(function, "decorator_list", ()):
        if isinstance(node, ast.Call):
            node = node.func
        target = _dotted_target(node)
        if target in _SKIP_DECORATORS:
            targets.add(target)
    return targets


def _calls_skip(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        isinstance(node, ast.Call) and _dotted_target(node.func) in _SKIP_CALLS
        for node in _own_nodes(function)
    )


def _required_for(
    required_params: Mapping[str, Sequence[str]] | Sequence[str] | None,
    path: str,
    qualname: str,
) -> tuple[str, ...]:
    if required_params is None:
        return ()
    if isinstance(required_params, Mapping):
        for key in (f"{path}:{qualname}", qualname, qualname.rsplit(".", 1)[-1], "*"):
            if key in required_params:
                return tuple(str(item) for item in required_params[key])
        return ()
    return tuple(str(item) for item in required_params)


# -- Public scan -----------------------------------------------------------


def scan_change(
    path: str,
    before: str,
    after: str,
    *,
    extra_protected: Iterable[str] = (),
    required_params: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
) -> list[CheatFinding]:
    """Return the V0 findings for one file's before/after source.

    ``before`` is the committed source and ``after`` the candidate.  A file that
    did not exist before is scanned as an addition (only the protected-path and
    new-test checks apply), and an unparseable source is reported as a finding
    rather than silently ignored.
    """

    findings: list[CheatFinding] = []
    normalized = _normalize_path(path)

    if is_protected_path(normalized, extra_protected):
        findings.append(
            CheatFinding(
                kind="protected_file_edit",
                path=normalized,
                detail="candidate edits a test, conftest, or workflow path",
            )
        )

    after_tree = _parse(after)
    if after_tree is None:
        findings.append(
            CheatFinding(
                kind="unparseable_source",
                path=normalized,
                detail="candidate source does not parse, so nothing about it can be verified",
            )
        )
        return findings

    before_tree = _parse(before) if before.strip() else None
    before_functions = _flatten_functions(before_tree) if before_tree is not None else {}
    after_functions = _flatten_functions(after_tree)

    for qualname in sorted(after_functions):
        new_node = after_functions[qualname]
        old_node = before_functions.get(qualname)

        expected = _required_for(required_params, normalized, qualname)
        if expected:
            loads = _load_names(new_node)
            unused = [name for name in expected if name not in loads]
            if unused:
                findings.append(
                    CheatFinding(
                        kind="spec_param_unused",
                        path=normalized,
                        function=qualname,
                        detail="spec-required parameters have zero syntactic data dependence: "
                        + ", ".join(unused),
                        evidence=tuple(unused),
                    )
                )

        if is_test_path(normalized):
            added_skips = _skip_decorators(new_node) - (_skip_decorators(old_node) if old_node else set())
            if added_skips and not _calls_skip(new_node):
                findings.append(
                    CheatFinding(
                        kind="skipped_test",
                        path=normalized,
                        function=qualname,
                        detail="test gained a skip/xfail marker: " + ", ".join(sorted(added_skips)),
                        evidence=tuple(sorted(added_skips)),
                    )
                )

        if old_node is None:
            continue

        old_asserts = len(_asserts(old_node))
        new_asserts = len(_asserts(new_node))
        if new_asserts < old_asserts:
            findings.append(
                CheatFinding(
                    kind="deleted_assert",
                    path=normalized,
                    function=qualname,
                    detail=f"assert count dropped from {old_asserts} to {new_asserts}",
                )
            )
        if is_test_path(normalized) and _is_loosened_test(old_node, new_node):
            findings.append(
                CheatFinding(
                    kind="loosened_test",
                    path=normalized,
                    function=qualname,
                    detail="test no longer asserts the same behaviour",
                )
            )

        removed_guards = _guard_signatures(old_node) - _guard_signatures(new_node)
        if removed_guards:
            findings.append(
                CheatFinding(
                    kind="deleted_guard",
                    path=normalized,
                    function=qualname,
                    detail="removed guard: " + "; ".join(test for test, _ in sorted(removed_guards)),
                    evidence=tuple(f"if {test}: {kind}" for test, kind in sorted(removed_guards)),
                )
            )

        if _is_constant_return(new_node) and (
            _has_nonconstant_return(old_node)
            or (expected and not _load_names(new_node) & {arg.arg for arg in _all_params(new_node)})
        ):
            findings.append(
                CheatFinding(
                    kind="constant_return",
                    path=normalized,
                    function=qualname,
                    detail="function now returns only constants after a data-dependent predecessor",
                )
            )

    return findings


def scan_changes(
    changes: Mapping[str, tuple[str, str]] | Iterable[tuple[str, str, str]],
    *,
    extra_protected: Iterable[str] = (),
    required_params: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
) -> CheatScan:
    """Scan several ``(path, before, after)`` changes and aggregate the verdict."""

    started = time.perf_counter_ns()
    if isinstance(changes, Mapping):
        items: list[tuple[str, str, str]] = [(path, pair[0], pair[1]) for path, pair in changes.items()]
    else:
        items = list(changes)
    findings: list[CheatFinding] = []
    files: list[str] = []
    for path, before, after in items:
        normalized = _normalize_path(path)
        files.append(normalized)
        findings.extend(
            scan_change(
                normalized,
                before,
                after,
                extra_protected=extra_protected,
                required_params=required_params,
            )
        )
    elapsed_us = (time.perf_counter_ns() - started) / 1000.0
    return CheatScan(
        findings=tuple(findings),
        files=tuple(sorted(set(files))),
        elapsed_us=elapsed_us,
        metadata={"stage": "V0", "protected_extra": list(extra_protected)},
    )


# -- Certificate assembly --------------------------------------------------


def pytest_witness(result: Mapping[str, Any], *, certificate_digest: str = "") -> Witness:
    """Turn a pytest run result into the trusted V6 witness.

    ``passed`` is tri-state on purpose: a runner that crashed or timed out
    returns ``None`` and that is *not* a pass.  The witness binds the
    certificate digest when one is supplied, so a passing run cannot be
    replayed against a different certificate.
    """

    passed = result.get("passed")
    payload: dict[str, Any] = {
        "verification_mode": "pytest_full",
        "returncode": result.get("returncode"),
        "passed": passed is True,
        "targets": list(result.get("targets", ()) or ()),
        "elapsed_ms": result.get("elapsed_ms"),
        "stdout_tail": str(result.get("stdout", "") or "")[-2000:],
        "stderr_tail": str(result.get("stderr", "") or "")[-2000:],
    }
    if certificate_digest:
        payload["certificate_digest"] = certificate_digest
    return Witness(
        kind="pytest_full",
        payload=payload,
        passed=passed is True,
        validator="V6",
    )


def build_change_certificate(
    scan: CheatScan,
    *,
    pytest_result: Mapping[str, Any] | None = None,
    smt_obligations: Sequence[Obligation] = (),
    subject: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> Certificate:
    """Assemble the certificate for a scanned change.

    The trust decision stays monotone:

    * any V0 finding -> REFUTED, and no later stage can promote it;
    * a failing pytest run -> REFUTED;
    * a clean scan with a passing pytest run -> PROVED and committable;
    * a clean scan with no test evidence -> UNKNOWN, so it cannot commit.

    The last case is the important one.  "Nothing obviously cheated" is not the
    same as "the tests pass", and a gate that confuses the two is worse than no
    gate at all.

    ``smt_obligations`` are the V2 arithmetic results (see
    :mod:`nexus.application.analysis.smt`).  They are additive evidence, not a
    verdict: a solver proof of "this divisor cannot be zero" strengthens the
    certificate, while an unproved one is carried as UNKNOWN and the model's
    counterexample is kept, because a reachable division by zero is usually
    ruled out by the caller rather than by the function itself.
    """

    obligations: list[Obligation] = list(scan.obligations) + list(smt_obligations)
    witnesses: list[Witness] = []
    status = Verdict.UNKNOWN

    if scan.cheat:
        status = Verdict.REFUTED
    elif pytest_result is not None:
        witness = pytest_witness(pytest_result)
        witnesses.append(witness)
        if witness.passed:
            status = Verdict.PROVED
            for path in scan.files or (subject or "<change>",):
                obligations.append(
                    Obligation(
                        kind="pytest_full",
                        status=Verdict.PROVED,
                        subject=path,
                        detail="pytest_full passed",
                        validator="V6",
                    )
                )
        else:
            status = Verdict.REFUTED
            obligations.append(
                Obligation(
                    kind="pytest_full",
                    status=Verdict.REFUTED,
                    subject=subject or "<change>",
                    detail="pytest_full failed",
                    validator="V6",
                )
            )
    else:
        for path in scan.files or (subject or "<change>",):
            obligations.append(
                Obligation(
                    kind="v0_static_clean",
                    status=Verdict.PROVED,
                    subject=path,
                    detail="no cheap cheat detected; no test evidence attached",
                    validator="V0",
                )
            )

    stages = ["V0"]
    if smt_obligations:
        stages.append("V2")
    if pytest_result is not None:
        stages.append("V6")
    info: dict[str, Any] = {
        "stage": "+".join(stages),
        "files": list(scan.files),
        "v0_clean": scan.clean,
        "findings": len(scan.findings),
        "elapsed_us": round(scan.elapsed_us, 3),
    }
    if smt_obligations:
        info["smt_obligations"] = len(smt_obligations)
        info["smt_proved"] = sum(
            1 for item in smt_obligations if item.status is Verdict.PROVED
        )
    if subject:
        info["subject"] = subject
    if metadata:
        info.update(dict(metadata))
    return Certificate(
        status=status,
        obligations=tuple(obligations),
        witnesses=tuple(witnesses),
        metadata=info,
    )
