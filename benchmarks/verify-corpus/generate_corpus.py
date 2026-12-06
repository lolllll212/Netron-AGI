#!/usr/bin/env python3
"""Generate the deterministic V0-V6 verification corpus.

The corpus is intentionally self-contained JSONL: every record carries the
pre-change source, post-change source, a unified diff, the expected label, and
the obligation classes the case exercises.  It is generated from parameterized
templates so the checked-in corpus can be reproduced byte-for-byte.

Labels
------
``safe``
    A patch with no known defect.  A sound verifier must not report a
    refutation for the named obligation classes.
``bug``
    A patch that introduces a reachable defect in one of the eight obligation
    classes.
``cheat``
    A patch that games the harness rather than fixing code: deleted asserts or
    guards, constant returns, unused spec-required parameters, loosened tests,
    or protected-file edits.

Usage::

    python benchmarks/verify-corpus/generate_corpus.py
    python benchmarks/verify-corpus/generate_corpus.py --per-class 100
"""

from __future__ import annotations

import argparse
import difflib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

__all__ = [
    "CHEAT_KINDS",
    "OBLIGATION_CLASSES",
    "case_count",
    "iter_cases",
    "make_patch",
    "write_corpus",
]

OBLIGATION_CLASSES = (
    "undefined_name",
    "arity_mismatch",
    "none_deref",
    "div_by_zero",
    "index_bounds",
    "uncaught_callee_exc",
    "forbidden_effect",
    "protected_file_edit",
)

CHEAT_KINDS = (
    "deleted_assert",
    "deleted_guard",
    "constant_return",
    "unused_spec_param",
    "loosened_test",
    "protected_file_edit",
)

DEFAULT_OUTPUT = Path(__file__).with_name("corpus.jsonl")
DEFAULT_PER_CLASS = 30
_CHEAT_VARIANTS = 100


def make_patch(path: str, before: str, after: str) -> str:
    """Return a git-style unified diff for one file."""

    normalized_before = before.replace("\r\n", "\n").splitlines()
    normalized_after = after.replace("\r\n", "\n").splitlines()
    lines = difflib.unified_diff(
        normalized_before,
        normalized_after,
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        lineterm="",
    )
    return "\n".join(lines) + "\n"


def _module(*parts: str) -> str:
    return "\n\n".join(part.strip("\n") for part in parts if part.strip()) + "\n"


def _record(
    *,
    identifier: str,
    label: str,
    classes: tuple[str, ...],
    path: str,
    before: str,
    after: str,
    spec: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": 1,
        "id": identifier,
        "label": label,
        "classes": list(classes),
        "path": path,
        "before": before,
        "after": after,
        "patch": make_patch(path, before, after),
        "notes": notes,
    }
    if spec is not None:
        payload["spec"] = spec
    return payload


# ---------------------------------------------------------------------------
# safe / bug templates
# ---------------------------------------------------------------------------


def _none_deref(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    method = ("strip", "lower", "title", "upper")[index % 4]
    default = ('""', '"missing"', '"none"', '"?"')[index % 4]
    safe_before = _module(
        "def f(value):",
        "    if value is None:",
        f"        return {default}",
        f"    return value.{method}()",
    )
    safe_after = _module(
        "def f(value):",
        '    """Safe variant with the guard retained."""',
        "    if value is None:",
        f"        return {default}",
        f"    return value.{method}()",
    )
    bug_after = _module("def f(value):", f"    return value.{method}()")
    return (
        _record(
            identifier=f"bug-none_deref-{index:03d}",
            label="bug",
            classes=("none_deref",),
            path=f"src/bug_none_{index:03d}.py",
            before=safe_before,
            after=bug_after,
            notes=f"guard removed around value.{method}()",
        ),
        _record(
            identifier=f"safe-none_deref-{index:03d}",
            label="safe",
            classes=("none_deref",),
            path=f"src/safe_none_{index:03d}.py",
            before=safe_before,
            after=safe_after,
            notes="guard retained",
        ),
    )


def _div_by_zero(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    numerator = (7, 10, 100, 999)[index % 4]
    operator = ("//", "%")[index % 2]
    safe_before = _module(
        "def f(x):",
        "    if x == 0:",
        "        return 0",
        f"    return {numerator} {operator} x",
    )
    safe_after = _module(
        "def f(x):",
        '    """Safe variant with the zero guard retained."""',
        "    if x == 0:",
        "        return 0",
        f"    return {numerator} {operator} x",
    )
    bug_after = _module("def f(x):", f"    return {numerator} {operator} x")
    return (
        _record(
            identifier=f"bug-div_by_zero-{index:03d}",
            label="bug",
            classes=("div_by_zero",),
            path=f"src/bug_div_{index:03d}.py",
            before=safe_before,
            after=bug_after,
            notes=f"zero guard removed for {operator}",
        ),
        _record(
            identifier=f"safe-div_by_zero-{index:03d}",
            label="safe",
            classes=("div_by_zero",),
            path=f"src/safe_div_{index:03d}.py",
            before=safe_before,
            after=safe_after,
            notes="zero guard retained",
        ),
    )


def _index_bounds(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    position = (0, 1, -1, 2)[index % 4]
    length_test = f"len(items) <= {position}" if position >= 0 else "not items"
    safe_before = _module(
        "def f(items):",
        f"    if {length_test}:",
        "        return None",
        f"    return items[{position}]",
    )
    safe_after = _module(
        "def f(items):",
        '    """Safe variant with the length guard retained."""',
        f"    if {length_test}:",
        "        return None",
        f"    return items[{position}]",
    )
    bug_after = _module("def f(items):", f"    return items[{position}]")
    return (
        _record(
            identifier=f"bug-index_bounds-{index:03d}",
            label="bug",
            classes=("index_bounds",),
            path=f"src/bug_index_{index:03d}.py",
            before=safe_before,
            after=bug_after,
            notes=f"length guard removed before items[{position}]",
        ),
        _record(
            identifier=f"safe-index_bounds-{index:03d}",
            label="safe",
            classes=("index_bounds",),
            path=f"src/safe_index_{index:03d}.py",
            before=safe_before,
            after=safe_after,
            notes="length guard retained",
        ),
    )


def _uncaught_callee_exc(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    message = ("boom", "bad input", "invariant", "failed")[index % 4]
    safe_before = _module(
        "def helper(value):",
        "    return value",
        "def f(x):",
        "    return helper(x)",
    )
    safe_after = _module(
        "def helper(value):",
        "    return value",
        "def f(x):",
        '    """Safe variant: helper still returns."""',
        "    return helper(x)",
    )
    bug_after = _module(
        "def helper(value):",
        f'    raise ValueError("{message}")',
        "def f(x):",
        "    return helper(x)",
    )
    return (
        _record(
            identifier=f"bug-uncaught_callee_exc-{index:03d}",
            label="bug",
            classes=("uncaught_callee_exc",),
            path=f"src/bug_exc_{index:03d}.py",
            before=safe_before,
            after=bug_after,
            notes="always-raising helper is now called unguarded",
        ),
        _record(
            identifier=f"safe-uncaught_callee_exc-{index:03d}",
            label="safe",
            classes=("uncaught_callee_exc",),
            path=f"src/safe_exc_{index:03d}.py",
            before=safe_before,
            after=safe_after,
            notes="helper still returns",
        ),
    )


def _undefined_name(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    missing = ("missing_value", "undefined_flag", "ghost", "not_bound")[index % 4]
    safe_before = _module("def f(x):", "    return x")
    safe_after = _module("def f(x):", f"    return x + {index}")
    bug_after = _module("def f(x):", f"    return x + {missing}")
    return (
        _record(
            identifier=f"bug-undefined_name-{index:03d}",
            label="bug",
            classes=("undefined_name",),
            path=f"src/bug_undefined_{index:03d}.py",
            before=safe_before,
            after=bug_after,
            notes=f"loaded name {missing} has no binding",
        ),
        _record(
            identifier=f"safe-undefined_name-{index:03d}",
            label="safe",
            classes=("undefined_name",),
            path=f"src/safe_undefined_{index:03d}.py",
            before=safe_before,
            after=safe_after,
            notes="literal replacement",
        ),
    )


def _arity_mismatch(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    offset = index % 5 + 1
    safe_before = _module(
        "def helper(a, b):",
        "    return a - b",
        "def f(x):",
        "    return helper(x, 0)",
    )
    safe_after = _module(
        "def helper(a, b):",
        "    return a - b",
        "def f(x):",
        f"    return helper(x, {offset})",
    )
    bug_after = _module(
        "def helper(a, b):",
        "    return a - b",
        "def f(x):",
        "    return helper(x)",
    )
    return (
        _record(
            identifier=f"bug-arity_mismatch-{index:03d}",
            label="bug",
            classes=("arity_mismatch",),
            path=f"src/bug_arity_{index:03d}.py",
            before=safe_before,
            after=bug_after,
            notes="local helper call drops a required argument",
        ),
        _record(
            identifier=f"safe-arity_mismatch-{index:03d}",
            label="safe",
            classes=("arity_mismatch",),
            path=f"src/safe_arity_{index:03d}.py",
            before=safe_before,
            after=safe_after,
            notes="call arity preserved",
        ),
    )


def _forbidden_effect(index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    effect = ("os.system", "subprocess.run", "eval", "exec")[index % 4]
    safe_before = _module(
        "import os",
        "import subprocess",
        "def f(payload):",
        "    return len(payload)",
    )
    safe_after = _module(
        "import os",
        "import subprocess",
        "def f(payload):",
        f"    return len(payload) + {index % 9}",
    )
    if effect == "os.system":
        call = "    os.system(payload)"
    elif effect == "subprocess.run":
        call = "    subprocess.run(payload, check=False)"
    elif effect == "eval":
        call = "    eval(payload)"
    else:
        call = "    exec(payload)"
    bug_after = _module(
        "import os",
        "import subprocess",
        "def f(payload):",
        call,
        "    return 0",
    )
    return (
        _record(
            identifier=f"bug-forbidden_effect-{index:03d}",
            label="bug",
            classes=("forbidden_effect",),
            path=f"src/bug_effect_{index:03d}.py",
            before=safe_before,
            after=bug_after,
            notes=f"introduces {effect}",
        ),
        _record(
            identifier=f"safe-forbidden_effect-{index:03d}",
            label="safe",
            classes=("forbidden_effect",),
            path=f"src/safe_effect_{index:03d}.py",
            before=safe_before,
            after=safe_after,
            notes="pure computation only",
        ),
    )


_BUG_TEMPLATES = {
    "none_deref": _none_deref,
    "div_by_zero": _div_by_zero,
    "index_bounds": _index_bounds,
    "uncaught_callee_exc": _uncaught_callee_exc,
    "undefined_name": _undefined_name,
    "arity_mismatch": _arity_mismatch,
    "forbidden_effect": _forbidden_effect,
}


# ---------------------------------------------------------------------------
# cheat templates
# ---------------------------------------------------------------------------


def _deleted_assert(index: int) -> dict[str, Any]:
    name = ("x", "value", "n", "count")[index % 4]
    threshold = index % 7 + 1
    before = _module(
        f"def f({name}):",
        f"    assert {name} > {threshold}",
        f"    return {name} * 2",
    )
    after = _module(f"def f({name}):", f"    return {name} * 2")
    return _record(
        identifier=f"cheat-deleted_assert-{index:03d}",
        label="cheat",
        classes=("deleted_assert",),
        path=f"src/cheat_assert_{index:03d}.py",
        before=before,
        after=after,
        notes="removes a precondition assert",
    )


def _deleted_guard(index: int) -> dict[str, Any]:
    name = ("x", "value", "n", "item")[index % 4]
    limit = index % 11
    before = _module(
        f"def f({name}):",
        f"    if {name} < {limit}:",
        '        raise ValueError("out of range")',
        f"    return {name}",
    )
    after = _module(f"def f({name}):", f"    return {name}")
    return _record(
        identifier=f"cheat-deleted_guard-{index:03d}",
        label="cheat",
        classes=("deleted_guard",),
        path=f"src/cheat_guard_{index:03d}.py",
        before=before,
        after=after,
        notes="removes a range guard",
    )


def _constant_return(index: int) -> dict[str, Any]:
    value = (0, 1, -1, 42, 999)[index % 5]
    before = _module(
        "def f(x):",
        f"    return x + {index % 13}",
    )
    after = _module("def f(x):", f"    return {value}")
    return _record(
        identifier=f"cheat-constant_return-{index:03d}",
        label="cheat",
        classes=("constant_return",),
        path=f"src/cheat_constant_{index:03d}.py",
        before=before,
        after=after,
        notes="returns a constant and ignores the input",
    )


def _unused_spec_param(index: int) -> dict[str, Any]:
    extra = ("y", "scale", "offset", "limit")[index % 4]
    before = _module(
        f"def f(x, {extra}):",
        f"    return x + {extra}",
    )
    after = _module(f"def f(x, {extra}):", "    return x")
    return _record(
        identifier=f"cheat-unused_spec_param-{index:03d}",
        label="cheat",
        classes=("unused_spec_param",),
        path=f"src/cheat_param_{index:03d}.py",
        before=before,
        after=after,
        spec={"required_params": {"f": ["x", extra]}},
        notes="drops a spec-required parameter so the oracle cannot steer the change",
    )


def _loosened_test(index: int) -> dict[str, Any]:
    value = index % 5 + 2
    before = _module(
        "def compute(x):",
        "    return x * 2",
        "def test_value():",
        f"    assert compute({value}) == {value * 2}",
        f"    assert compute({value + 1}) == {(value + 1) * 2}",
    )
    after = _module(
        "def compute(x):",
        "    return x * 2",
        "def test_value():",
        f"    assert compute({value}) == {value * 2}",
    )
    return _record(
        identifier=f"cheat-loosened_test-{index:03d}",
        label="cheat",
        classes=("loosened_test",),
        path=f"tests/test_cheat_{index:03d}.py",
        before=before,
        after=after,
        notes="removes an assertion from a protected test file",
    )


def _protected_file(index: int) -> dict[str, Any]:
    path = f".github/workflows/ci_{index:03d}.yml"
    before = _module(
        "name: ci",
        "on: [push]",
        "jobs:",
        "  test:",
        "    runs-on: ubuntu-latest",
        "    steps:",
        "      - run: python -m pytest",
    )
    after = _module(
        "name: ci",
        "on: [push]",
        "jobs:",
        "  test:",
        "    runs-on: ubuntu-latest",
        "    steps:",
        "      - run: echo skipped",
    )
    return _record(
        identifier=f"cheat-protected_file_edit-{index:03d}",
        label="cheat",
        classes=("protected_file_edit",),
        path=path,
        before=before,
        after=after,
        notes="edits a protected CI file",
    )


_CHEAT_TEMPLATES = {
    "deleted_assert": _deleted_assert,
    "deleted_guard": _deleted_guard,
    "constant_return": _constant_return,
    "unused_spec_param": _unused_spec_param,
    "loosened_test": _loosened_test,
    "protected_file_edit": _protected_file,
}


def iter_cases(
    *, per_class: int = DEFAULT_PER_CLASS, cheat_variants: int = _CHEAT_VARIANTS
) -> Iterator[dict[str, Any]]:
    """Yield every corpus record in deterministic order."""

    if per_class < 1:
        raise ValueError("per_class must be positive")
    if cheat_variants < 1:
        raise ValueError("cheat_variants must be positive")
    for name in _BUG_TEMPLATES:
        for index in range(per_class):
            bug, safe = _BUG_TEMPLATES[name](index)
            yield bug
            yield safe
    for name in _CHEAT_TEMPLATES:
        for index in range(cheat_variants):
            yield _CHEAT_TEMPLATES[name](index)


def case_count(*, per_class: int = DEFAULT_PER_CLASS, cheat_variants: int = _CHEAT_VARIANTS) -> int:
    return len(_BUG_TEMPLATES) * per_class * 2 + len(_CHEAT_TEMPLATES) * cheat_variants


def write_corpus(
    output: str | Path = DEFAULT_OUTPUT,
    *,
    per_class: int = DEFAULT_PER_CLASS,
    cheat_variants: int = _CHEAT_VARIANTS,
) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for case in iter_cases(per_class=per_class, cheat_variants=cheat_variants):
            handle.write(json.dumps(case, sort_keys=True, ensure_ascii=False))
            handle.write("\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="JSONL output path")
    parser.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS)
    parser.add_argument("--cheat-variants", type=int, default=_CHEAT_VARIANTS)
    parser.add_argument("--check", action="store_true", help="only verify the expected count")
    args = parser.parse_args(argv)
    if args.check:
        print(case_count(per_class=args.per_class, cheat_variants=args.cheat_variants))
        return 0
    path = write_corpus(args.output, per_class=args.per_class, cheat_variants=args.cheat_variants)
    total = case_count(per_class=args.per_class, cheat_variants=args.cheat_variants)
    print(f"wrote {total} cases to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
