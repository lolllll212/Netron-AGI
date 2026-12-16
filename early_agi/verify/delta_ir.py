"""Delta extraction: unified diff -> changed files/functions -> CFG/SSA slice.

The authoritative parser is Python's :mod:`ast`.  When a repository has a
persisted RepoSearch index, call/import facts are opportunistically enriched
through the native tree-sitter index; the fallback is exact source parsing, so
verification never depends on a built extension or a warm index.
"""

from __future__ import annotations

import ast
import difflib
import os
import re
import subprocess
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = [
    "CFG",
    "CFGBlock",
    "ChangedFile",
    "ChangedFunction",
    "DeltaIR",
    "FilePatch",
    "FunctionSlice",
    "Hunk",
    "SSADefinition",
    "SSAPhi",
    "SSASlice",
    "SSAUse",
    "apply_hunks",
    "build_cfg",
    "build_ssa",
    "changed_functions",
    "diff_functions",
    "extract_delta",
    "make_unified_diff",
    "parse_diff",
    "parse_unified_diff",
]

_PROTECTED_PREFIXES = ("tests/", "test/", ".github/workflows/")
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_GIT_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+?)$")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in sorted(value, key=repr))
    return value


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "old_start": self.old_start,
            "old_count": self.old_count,
            "new_start": self.new_start,
            "new_count": self.new_count,
            "lines": [list(item) for item in self.lines],
        }


@dataclass(frozen=True)
class FilePatch:
    path: str
    before_path: str | None
    after_path: str | None
    is_new: bool
    is_deleted: bool
    hunks: tuple[Hunk, ...]

    @property
    def change(self) -> str:
        if self.is_new:
            return "added"
        if self.is_deleted:
            return "deleted"
        return "modified"


@dataclass(frozen=True)
class CFGBlock:
    block_id: int
    kind: str
    start_line: int
    end_line: int
    statements: tuple[str, ...]
    successors: tuple[int, ...] = ()
    predecessors: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "kind": self.kind,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "statements": list(self.statements),
            "successors": list(self.successors),
            "predecessors": list(self.predecessors),
        }


@dataclass(frozen=True)
class CFG:
    blocks: tuple[CFGBlock, ...]
    edges: tuple[tuple[int, int, str], ...]
    entry: int
    exits: tuple[int, ...]

    def block(self, block_id: int) -> CFGBlock:
        return self.blocks[block_id]

    def as_dict(self) -> dict[str, Any]:
        return {
            "blocks": [block.as_dict() for block in self.blocks],
            "edges": [list(edge) for edge in self.edges],
            "entry": self.entry,
            "exits": list(self.exits),
        }


@dataclass(frozen=True)
class SSADefinition:
    name: str
    version: int
    line: int
    kind: str
    text: str = ""
    uses: tuple[tuple[str, int], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "line": self.line,
            "kind": self.kind,
            "text": self.text,
            "uses": [list(item) for item in self.uses],
        }


@dataclass(frozen=True)
class SSAUse:
    name: str
    version: int
    line: int
    context: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version, "line": self.line, "context": self.context}


@dataclass(frozen=True)
class SSAPhi:
    name: str
    version: int
    line: int
    incoming: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "line": self.line,
            "incoming": list(self.incoming),
        }


@dataclass(frozen=True)
class SSASlice:
    definitions: tuple[SSADefinition, ...] = ()
    uses: tuple[SSAUse, ...] = ()
    phis: tuple[SSAPhi, ...] = ()

    @property
    def defs(self) -> tuple[SSADefinition, ...]:
        return self.definitions

    def definitions_of(self, name: str) -> tuple[SSADefinition, ...]:
        return tuple(item for item in self.definitions if item.name == name)

    def as_dict(self) -> dict[str, Any]:
        return {
            "definitions": [item.as_dict() for item in self.definitions],
            "uses": [item.as_dict() for item in self.uses],
            "phis": [item.as_dict() for item in self.phis],
        }


@dataclass(frozen=True)
class FunctionSlice:
    """A changed function and the CFG/SSA facts needed by later stages."""

    path: str
    qualname: str
    change: str
    before_source: str = ""
    after_source: str = ""
    old_lineno: int = 0
    new_lineno: int = 0
    changed_lines: tuple[int, ...] = ()
    cfg: CFG | None = None
    ssa: SSASlice | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]

    @property
    def source(self) -> str:
        return self.after_source or self.before_source

    @property
    def functions(self) -> tuple[FunctionSlice, ...]:
        return (self,)

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "qualname": self.qualname,
            "change": self.change,
            "before_source": self.before_source,
            "after_source": self.after_source,
            "old_lineno": self.old_lineno,
            "new_lineno": self.new_lineno,
            "changed_lines": list(self.changed_lines),
            "cfg": self.cfg.as_dict() if self.cfg else None,
            "ssa": self.ssa.as_dict() if self.ssa else None,
            "metadata": dict(self.metadata),
        }


ChangedFunction = FunctionSlice


@dataclass(frozen=True)
class ChangedFile:
    path: str
    change: str
    before_source: str = ""
    after_source: str = ""
    functions: tuple[FunctionSlice, ...] = ()
    patch: FilePatch | None = None

    @property
    def protected(self) -> bool:
        normalized = _normalize_path(self.path)
        return normalized.startswith(_PROTECTED_PREFIXES) or normalized == "conftest.py"


@dataclass(frozen=True)
class DeltaIR:
    root: str
    files: tuple[ChangedFile, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def changed_functions(self) -> tuple[FunctionSlice, ...]:
        return tuple(function for file in self.files for function in file.functions)

    @property
    def functions(self) -> tuple[FunctionSlice, ...]:
        return self.changed_functions

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(file.path for file in self.files)

    def file(self, path: str) -> ChangedFile | None:
        normalized = str(path).replace("\\", "/")
        for item in self.files:
            if item.path == normalized:
                return item
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "files": [
                {
                    "path": file.path,
                    "change": file.change,
                    "before_source": file.before_source,
                    "after_source": file.after_source,
                    "functions": [function.as_dict() for function in file.functions],
                }
                for file in self.files
            ],
            "metadata": dict(self.metadata),
        }


def _hunk_lines(lines: Sequence[str], start: int) -> tuple[Hunk, int]:
    match = _HUNK.match(lines[start])
    if not match:
        raise ValueError(f"malformed hunk header: {lines[start]!r}")
    old_start = int(match.group(1))
    old_count = int(match.group(2) or "1")
    new_start = int(match.group(3))
    new_count = int(match.group(4) or "1")
    index = start + 1
    body: list[tuple[str, str]] = []
    while index < len(lines):
        line = lines[index]
        if line.startswith("@@"):
            break
        if line.startswith("diff --git "):
            break
        if line.startswith("\\"):
            index += 1
            continue
        if not line:
            # Empty context line in a partially stripped patch is rare; keep it
            # as context without a leading space.
            body.append((" ", ""))
            index += 1
            continue
        tag = line[0]
        if tag not in " +-":
            break
        body.append((tag, line[1:]))
        index += 1
    return Hunk(old_start, old_count, new_start, new_count, tuple(body)), index


def _clean_diff_path(value: str) -> str | None:
    value = value.split("\t", 1)[0].strip()
    if value in {"/dev/null", "dev/null"}:
        return None
    if value.startswith(("a/", "b/")):
        value = value[2:]
    return _normalize_path(value) or None


def parse_unified_diff(patch: str | bytes) -> tuple[FilePatch, ...]:
    """Parse a git/unified diff into file patches and hunks.

    Binary hunks are ignored (they are not Python verification targets).  Rename
    metadata is tolerated; the file is treated as a modification of the target.
    """

    text = patch.decode("utf-8", "replace") if isinstance(patch, bytes) else str(patch)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    patches: list[FilePatch] = []
    index = 0
    current_path: str | None = None
    before_path: str | None = None
    after_path: str | None = None
    is_new = False
    is_deleted = False
    hunks: list[Hunk] = []
    git_header_path: str | None = None

    def flush() -> None:
        nonlocal current_path, before_path, after_path, is_new, is_deleted, hunks
        if current_path is None and after_path is None and before_path is None and not hunks:
            return
        path = after_path or before_path or current_path
        if not path:
            before_path = after_path = current_path = None
            is_new = is_deleted = False
            hunks = []
            return
        patches.append(
            FilePatch(
                path=path,
                before_path=before_path,
                after_path=after_path,
                is_new=is_new or (before_path is None and bool(hunks)),
                is_deleted=is_deleted or (after_path is None and bool(hunks)),
                hunks=tuple(hunks),
            )
        )
        current_path = None
        before_path = None
        after_path = None
        is_new = is_deleted = False
        hunks = []

    while index < len(lines):
        line = lines[index]
        git_match = _GIT_HEADER.match(line)
        if git_match:
            flush()
            git_header_path = _clean_diff_path(git_match.group(2))
            current_path = git_header_path
            index += 1
            continue
        if line.startswith("new file mode"):
            is_new = True
            index += 1
            continue
        if line.startswith("deleted file mode"):
            is_deleted = True
            index += 1
            continue
        if line.startswith("rename to "):
            after_path = _clean_diff_path(line[len("rename to ") :])
            index += 1
            continue
        if line.startswith("--- "):
            if before_path is not None or hunks:
                flush()
            before_path = _clean_diff_path(line[4:])
            current_path = current_path or before_path
            index += 1
            continue
        if line.startswith("+++ "):
            after_path = _clean_diff_path(line[4:])
            current_path = current_path or after_path
            index += 1
            continue
        if line.startswith("@@ "):
            hunk, index = _hunk_lines(lines, index)
            hunks.append(hunk)
            continue
        if line.startswith("Binary files"):
            index += 1
            continue
        index += 1
    flush()
    return tuple(patches)


parse_diff = parse_unified_diff


def _line_body(line: str) -> str:
    return line.rstrip("\r\n")


def apply_hunks(before: str, hunks: Iterable[Hunk]) -> str:
    """Apply hunks to a full before-source using original line coordinates."""

    source = before.replace("\r\n", "\n").replace("\r", "\n")
    old_lines = source.splitlines(keepends=True)
    if old_lines and not old_lines[-1].endswith("\n"):
        pass
    output: list[str] = []
    position = 0
    for hunk in hunks:
        start = max(0, hunk.old_start - 1) if hunk.old_count else max(0, hunk.old_start)
        if start < position:
            start = position
        output.extend(old_lines[position:start])
        cursor = start
        for tag, text in hunk.lines:
            if tag == " ":
                if cursor < len(old_lines):
                    output.append(old_lines[cursor])
                    cursor += 1
                else:
                    output.append(text + "\n")
            elif tag == "-":
                cursor += 1
            else:
                output.append(text + "\n")
        position = cursor
    output.extend(old_lines[position:])
    if output and not output[-1].endswith("\n") and source.endswith("\n"):
        output[-1] += "\n"
    return "".join(output)


def make_unified_diff(before: str, after: str, path: str = "module.py") -> str:
    normalized_before = before.replace("\r\n", "\n").splitlines(keepends=True)
    normalized_after = after.replace("\r\n", "\n").splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            normalized_before,
            normalized_after,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=3,
        )
    )


def _source_segment(node: ast.AST, source: str) -> str:
    segment = None
    if source:
        try:
            segment = ast.get_source_segment(source, node)
        except (IndexError, TypeError, ValueError):
            segment = None
    if segment:
        return segment
    try:
        return ast.unparse(node)
    except Exception:
        return f"<{type(node).__name__}>"


def _line_bounds(node: ast.AST) -> tuple[int, int]:
    return int(getattr(node, "lineno", 0) or 0), int(getattr(node, "end_lineno", 0) or 0)


class _MutableBlock:
    __slots__ = ("block_id", "end_line", "kind", "predecessors", "start_line", "statements", "successors")

    def __init__(self, block_id: int, kind: str, start_line: int, end_line: int) -> None:
        self.block_id = block_id
        self.kind = kind
        self.start_line = start_line
        self.end_line = end_line
        self.statements: list[str] = []
        self.successors: list[int] = []
        self.predecessors: list[int] = []


class _CFGBuilder:
    def __init__(self, source: str) -> None:
        self.source = source
        self.blocks: list[_MutableBlock] = []
        self.edges: set[tuple[int, int, str]] = set()
        self.exits: set[int] = set()

    def new_block(self, kind: str, start_line: int = 0, end_line: int = 0) -> int:
        block = _MutableBlock(len(self.blocks), kind, start_line, end_line)
        self.blocks.append(block)
        return block.block_id

    def connect(self, src: int | None, dst: int | None, label: str = "") -> None:
        if src is None or dst is None:
            return
        self.edges.add((src, dst, label))
        if dst not in self.blocks[src].successors:
            self.blocks[src].successors.append(dst)
        if src not in self.blocks[dst].predecessors:
            self.blocks[dst].predecessors.append(src)

    def add_statement(self, block: int, text: str, kind: str = "stmt") -> None:
        self.blocks[block].statements.append(text)
        self.blocks[block].kind = kind
        if kind in {"return", "raise"}:
            self.exits.add(block)

    def visit_seq(
        self,
        statements: Sequence[ast.stmt],
        current: int | None,
        *,
        loop_after: int | None = None,
        loop_header: int | None = None,
    ) -> int | None:
        for statement in statements:
            current = self.visit_stmt(
                statement,
                current,
                loop_after=loop_after,
                loop_header=loop_header,
            )
        return current

    def _loop(
        self,
        statement: ast.For | ast.AsyncFor | ast.While,
        current: int | None,
        body: Sequence[ast.stmt],
        orelse: Sequence[ast.stmt],
    ) -> int | None:
        header = self.new_block("loop", *(_line_bounds(statement)[:1] + _line_bounds(statement)[1:]))
        after = self.new_block("after_loop")
        self.connect(current, header, "enter")
        self.blocks[header].statements.append(
            f"while {ast.unparse(statement.test)}"
            if isinstance(statement, ast.While)
            else ast.unparse(statement.target)
        )
        body_entry = self.new_block("loop_body")
        self.connect(header, body_entry, "loop")
        body_end = self.visit_seq(body, body_entry, loop_after=after, loop_header=header)
        self.connect(body_end, header, "back")
        else_entry = self.new_block("loop_else")
        self.connect(header, else_entry, "exit")
        else_end = self.visit_seq(orelse, else_entry, loop_after=after, loop_header=header)
        self.connect(else_end, after, "after")
        return after

    def visit_stmt(
        self,
        statement: ast.stmt,
        current: int | None,
        *,
        loop_after: int | None = None,
        loop_header: int | None = None,
    ) -> int | None:
        start, end = _line_bounds(statement)
        if isinstance(statement, ast.If):
            test = self.new_block("if", start, start)
            self.connect(current, test)
            self.blocks[test].statements.append(f"if {ast.unparse(statement.test)}")
            merge = self.new_block("merge", end, end)
            then_entry = self.new_block("branch", start, start)
            self.connect(test, then_entry, "true")
            then_end = self.visit_seq(
                statement.body, then_entry, loop_after=loop_after, loop_header=loop_header
            )
            self.connect(then_end, merge)
            else_entry = self.new_block("branch", start, start)
            self.connect(test, else_entry, "false")
            else_end = self.visit_seq(
                statement.orelse, else_entry, loop_after=loop_after, loop_header=loop_header
            )
            self.connect(else_end, merge)
            return merge
        if isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            return self._loop(statement, current, statement.body, statement.orelse)
        if isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
            body = self.new_block("try", start, start)
            self.connect(current, body)
            self.blocks[body].statements.append(f"try ({len(statement.handlers)} handlers)")
            merge = self.new_block("merge", end, end)
            body_end = self.visit_seq(statement.body, body, loop_after=loop_after, loop_header=loop_header)
            self.connect(body_end, merge)
            for handler in statement.handlers:
                handler_block = self.new_block("except", _line_bounds(handler)[0], _line_bounds(handler)[1])
                self.connect(body, handler_block, "exception")
                self.blocks[handler_block].statements.append(
                    f"except {ast.unparse(handler.type) if handler.type else '*'}"
                )
                handler_end = self.visit_seq(
                    handler.body, handler_block, loop_after=loop_after, loop_header=loop_header
                )
                self.connect(handler_end, merge)
            else_end = self.visit_seq(statement.orelse, merge, loop_after=loop_after, loop_header=loop_header)
            finally_end = self.visit_seq(
                statement.finalbody, else_end, loop_after=loop_after, loop_header=loop_header
            )
            return finally_end
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            block = self.new_block("with", start, start)
            self.connect(current, block)
            self.blocks[block].statements.append(
                f"with {', '.join(ast.unparse(i.context_expr) for i in statement.items)}"
            )
            return self.visit_seq(statement.body, block, loop_after=loop_after, loop_header=loop_header)
        if isinstance(statement, ast.Match):
            block = self.new_block("match", start, start)
            self.connect(current, block)
            self.blocks[block].statements.append(f"match {ast.unparse(statement.subject)}")
            merge = self.new_block("merge", end, end)
            for case in statement.cases:
                case_block = self.new_block(
                    "case", _line_bounds(case.pattern)[0], _line_bounds(case.pattern)[1]
                )
                self.connect(block, case_block, "case")
                case_end = self.visit_seq(
                    case.body, case_block, loop_after=loop_after, loop_header=loop_header
                )
                self.connect(case_end, merge)
            return merge
        if isinstance(statement, (ast.Return, ast.Raise)):
            block = self.new_block("return" if isinstance(statement, ast.Return) else "raise", start, end)
            self.connect(current, block)
            self.blocks[block].statements.append(ast.unparse(statement))
            if isinstance(statement, ast.Raise) and statement.exc:
                self.blocks[block].statements.append(f"raises {ast.unparse(statement.exc)}")
            self.exits.add(block)
            return block
        if isinstance(statement, ast.Break):
            target = loop_after if loop_after is not None else current
            block = self.new_block("break", start, end)
            self.connect(current, block)
            self.blocks[block].statements.append("break")
            self.connect(block, target, "break")
            self.exits.add(block)
            return None
        if isinstance(statement, ast.Continue):
            target = loop_header if loop_header is not None else current
            block = self.new_block("continue", start, end)
            self.connect(current, block)
            self.blocks[block].statements.append("continue")
            self.connect(block, target, "continue")
            self.exits.add(block)
            return None
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            block = self.new_block("definition", start, end)
            self.connect(current, block)
            self.blocks[block].statements.append(ast.unparse(statement).splitlines()[0])
            return block
        block = self.new_block("stmt", start, end)
        self.connect(current, block)
        self.blocks[block].statements.append(_source_segment(statement, self.source))
        if isinstance(statement, ast.Assert):
            self.blocks[block].kind = "assert"
        return block

    def build(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> CFG:
        entry = self.new_block("entry", _line_bounds(function)[0], _line_bounds(function)[0])
        current = self.visit_seq(function.body, entry)
        if current is not None:
            self.exits.add(current)
        if not self.blocks:
            self.exits.add(entry)
        blocks = tuple(
            CFGBlock(
                block_id=block.block_id,
                kind=block.kind,
                start_line=block.start_line,
                end_line=block.end_line,
                statements=tuple(block.statements),
                successors=tuple(block.successors),
                predecessors=tuple(block.predecessors),
            )
            for block in self.blocks
        )
        edges = tuple(sorted(self.edges))
        return CFG(blocks=blocks, edges=edges, entry=entry, exits=tuple(sorted(self.exits)))


def build_cfg(function: ast.FunctionDef | ast.AsyncFunctionDef, source: str) -> CFG:
    return _CFGBuilder(source).build(function)


class _SSABuilder:
    def __init__(self, function: ast.FunctionDef | ast.AsyncFunctionDef, source: str) -> None:
        self.function = function
        self.source = source
        self.counter: dict[str, int] = {}
        self.current: dict[str, int] = {}
        self.definitions: list[SSADefinition] = []
        self.uses: list[SSAUse] = []
        self.phis: list[SSAPhi] = []
        self._branches: list[set[str]] = []

    def _next(self, name: str) -> int:
        self.counter[name] = self.counter.get(name, 0) + 1
        self.current[name] = self.counter[name]
        return self.counter[name]

    def _use(self, name: str, line: int, context: str = "") -> tuple[str, int]:
        version = self.current.get(name, 0)
        self.uses.append(SSAUse(name=name, version=version, line=line, context=context))
        return name, version

    def _expr_uses(self, node: ast.AST | None, line: int, context: str = "") -> tuple[tuple[str, int], ...]:
        if node is None:
            return ()
        result: list[tuple[str, int]] = []
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                result.append(self._use(child.id, int(getattr(child, "lineno", line) or line), context))
        return tuple(result)

    def _store(
        self, target: ast.AST, line: int, kind: str, text: str, used: tuple[tuple[str, int], ...]
    ) -> None:
        if isinstance(target, ast.Name):
            name = target.id
            version = self._next(name)
            self.definitions.append(
                SSADefinition(name=name, version=version, line=line, kind=kind, text=text, uses=used)
            )
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self._store(item, line, kind, text, used)
            return
        if isinstance(target, ast.Starred):
            self._store(target.value, line, kind, text, used)
            return
        dotted = _dotted_target(target)
        if dotted:
            self.definitions.append(
                SSADefinition(name=dotted, version=0, line=line, kind=f"{kind}:target", text=text, uses=used)
            )

    def _param_defs(self) -> None:
        args = [*self.function.args.posonlyargs, *self.function.args.args, *self.function.args.kwonlyargs]
        if self.function.args.vararg:
            args.append(self.function.args.vararg)
        if self.function.args.kwarg:
            args.append(self.function.args.kwarg)
        for argument in args:
            line = int(getattr(argument, "lineno", self.function.lineno) or self.function.lineno)
            version = self._next(argument.arg)
            self.definitions.append(
                SSADefinition(
                    name=argument.arg,
                    version=version,
                    line=line,
                    kind="parameter",
                    text=argument.arg,
                )
            )

    def _visit_statement(self, statement: ast.stmt) -> None:
        line = int(getattr(statement, "lineno", 0) or 0)
        text = _source_segment(statement, self.source)
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Nested definitions bind a name in the enclosing scope.
            self._store(ast.Name(id=statement.name, ctx=ast.Store()), line, "definition", text, ())
            return
        if isinstance(statement, ast.Assign):
            used = self._expr_uses(statement.value, line, "assign")
            for target in statement.targets:
                self._store(target, line, "assign", text, used)
        elif isinstance(statement, ast.AnnAssign):
            if statement.value is not None:
                used = self._expr_uses(statement.value, line, "annassign")
                self._store(statement.target, line, "assign", text, used)
        elif isinstance(statement, ast.AugAssign):
            used = list(self._expr_uses(statement.value, line, "augassign"))
            if isinstance(statement.target, ast.Name):
                used.append(self._use(statement.target.id, line, "augassign-target"))
            self._store(statement.target, line, "augassign", text, tuple(used))
        elif isinstance(statement, (ast.For, ast.AsyncFor)):
            used = self._expr_uses(statement.iter, line, "for")
            self._store(statement.target, line, "for", text, used)
            for child in statement.body:
                self._visit_statement(child)
            for child in statement.orelse:
                self._visit_statement(child)
        elif isinstance(statement, ast.While):
            self._expr_uses(statement.test, line, "while")
            for child in statement.body:
                self._visit_statement(child)
            for child in statement.orelse:
                self._visit_statement(child)
        elif isinstance(statement, ast.If):
            self._expr_uses(statement.test, line, "if")
            before = dict(self.current)
            for child in statement.body:
                self._visit_statement(child)
            then_state = dict(self.current)
            self.current = dict(before)
            for child in statement.orelse:
                self._visit_statement(child)
            else_state = dict(self.current)
            self.current = then_state
            for name in sorted(set(then_state) & set(else_state)):
                if then_state[name] != else_state[name]:
                    version = self._next(name)
                    self.phis.append(
                        SSAPhi(
                            name=name,
                            version=version,
                            line=line,
                            incoming=(then_state[name], else_state[name]),
                        )
                    )
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                self._expr_uses(item.context_expr, line, "with")
                if item.optional_vars is not None:
                    self._store(item.optional_vars, line, "with", text, ())
            for child in statement.body:
                self._visit_statement(child)
        elif isinstance(statement, ast.Try) or type(statement).__name__ == "TryStar":
            for child in statement.body:
                self._visit_statement(child)
            for handler in statement.handlers:
                if handler.type is not None:
                    self._expr_uses(handler.type, line, "except")
                merged = dict(self.current)
                if handler.name:
                    self._store(ast.Name(id=handler.name, ctx=ast.Store()), line, "except", text, ())
                for child in handler.body:
                    self._visit_statement(child)
                self.current = merged
            for child in statement.orelse:
                self._visit_statement(child)
            for child in statement.finalbody:
                self._visit_statement(child)
        elif isinstance(statement, ast.Match):
            self._expr_uses(statement.subject, line, "match")
            for case in statement.cases:
                for child in case.body:
                    self._visit_statement(child)
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            for alias in statement.names:
                name = alias.asname or alias.name.split(".")[0]
                self._store(ast.Name(id=name, ctx=ast.Store()), line, "import", text, ())
        elif isinstance(statement, ast.Return):
            self._expr_uses(statement.value, line, "return")
        elif isinstance(statement, ast.Raise):
            self._expr_uses(statement.exc, line, "raise")
            self._expr_uses(statement.cause, line, "raise-cause")
        elif isinstance(statement, ast.Expr):
            self._expr_uses(statement.value, line, "expr")
            for node in ast.walk(statement.value):
                if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                    used = self._expr_uses(node.value, line, "namedexpr")
                    self._store(node.target, int(node.lineno), "namedexpr", text, used)
        elif isinstance(statement, ast.Assert):
            self._expr_uses(statement.test, line, "assert")
            self._expr_uses(statement.msg, line, "assert-message")
        else:
            # Generic statement: still capture loads (e.g. Delete/Global).
            self._expr_uses(statement, line, "stmt")

    def build(self) -> SSASlice:
        self._param_defs()
        for statement in self.function.body:
            self._visit_statement(statement)
        return SSASlice(
            definitions=tuple(self.definitions),
            uses=tuple(self.uses),
            phis=tuple(self.phis),
        )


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


def build_ssa(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    source: str,
) -> SSASlice:
    return _SSABuilder(function, source).build()


def _flatten_functions(
    tree: ast.Module,
    source: str,
    prefix: str = "",
) -> dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, int, int]]:
    found: dict[str, tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, int, int]] = {}

    def walk_statements(statements: Sequence[ast.stmt], parent: str) -> None:
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = f"{parent}.{statement.name}" if parent else statement.name
                segment = _source_segment(statement, source)
                start, end = _line_bounds(statement)
                found[qualname] = (statement, segment, start, end)
                walk_statements(statement.body, qualname)
            elif isinstance(statement, ast.ClassDef):
                qualname = f"{parent}.{statement.name}" if parent else statement.name
                walk_statements(statement.body, qualname)

    walk_statements(tree.body, prefix)
    return found


def _parse(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _changed_line_numbers(before: str, after: str) -> tuple[int, ...]:
    matcher = difflib.SequenceMatcher(a=before.splitlines(), b=after.splitlines(), autojunk=False)
    changed: set[int] = set()
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if j1 == j2:
            changed.add(max(1, j1))
        else:
            changed.update(range(j1 + 1, j2 + 1))
    return tuple(sorted(changed))


def diff_functions(
    before: str,
    after: str,
    *,
    path: str = "module.py",
) -> tuple[FunctionSlice, ...]:
    """Return changed function slices for a before/after source pair."""

    before_tree = _parse(before)
    after_tree = _parse(after)
    before_functions = _flatten_functions(before_tree, before) if before_tree else {}
    after_functions = _flatten_functions(after_tree, after) if after_tree else {}
    names = sorted(set(before_functions) | set(after_functions))
    result: list[FunctionSlice] = []
    for qualname in names:
        old = before_functions.get(qualname)
        new = after_functions.get(qualname)
        old_source = old[1] if old else ""
        new_source = new[1] if new else ""
        if old and new and old_source == new_source:
            continue
        change = "modified" if old and new else "added" if new else "deleted"
        node = (new or old)[0]
        source = new_source or old_source
        cfg = None
        ssa = None
        try:
            if node is not None:
                cfg = build_cfg(node, source)
                ssa = build_ssa(node, source)
        except (RecursionError, ValueError):
            cfg = None
            ssa = None
        result.append(
            FunctionSlice(
                path=path,
                qualname=qualname,
                change=change,
                before_source=old_source,
                after_source=new_source,
                old_lineno=old[2] if old else 0,
                new_lineno=new[2] if new else 0,
                changed_lines=_changed_line_numbers(old_source, new_source),
                cfg=cfg,
                ssa=ssa,
            )
        )
    if not result and before != after:
        # Module-level edits still need an obligation surface.
        change = "modified" if before and after else "added" if after else "deleted"
        result.append(
            FunctionSlice(
                path=path,
                qualname="<module>",
                change=change,
                before_source=before,
                after_source=after,
                changed_lines=_changed_line_numbers(before, after),
            )
        )
    return tuple(result)


changed_functions = diff_functions


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _git_show(root: Path, path: str, ref: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "show", f"{ref}:{path}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def _git_diff(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "diff", "--no-color", "--unified=3"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def _normalize_path(value: str | os.PathLike[str]) -> str:
    text = str(value).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _reposearch_facts(root: Path, function: FunctionSlice, limit: int = 8) -> dict[str, Any]:
    """Optional tree-sitter/RepoSearch reference enrichment for changed calls."""

    index_file = root / ".netron" / "index" / "index.json"
    if not index_file.is_file():
        return {}
    tree = _parse(function.after_source)
    if tree is None:
        return {}
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dotted = _dotted_target(node.func)
            if dotted and "." not in dotted:
                calls.add(dotted)
    if not calls:
        return {}
    try:
        from early_agi.search import search_code
    except Exception:
        return {}
    references: dict[str, list[dict[str, Any]]] = {}
    for call in sorted(calls)[:limit]:
        try:
            hits = search_code(call, root, "ast", 5)
        except Exception:
            continue
        references[call] = [
            {"path": str(hit.get("file_path", "")), "line": int(hit.get("line_number", 0) or 0)}
            for hit in hits
            if isinstance(hit, Mapping)
        ]
    return {"references": references}


def extract_delta(
    root: str | os.PathLike[str],
    patch: str | os.PathLike[str] | None = None,
    *,
    files: Mapping[str, str] | Iterable[str] | None = None,
    changed_paths: Iterable[str] | None = None,
    before_sources: Mapping[str, str] | None = None,
    base_ref: str = "HEAD",
    use_reposearch: bool = True,
) -> DeltaIR:
    """Build a :class:`DeltaIR` from a patch, mapping, or working-tree paths.

    ``files`` maps path -> after-source when given a mapping, or is an iterable
    of paths whose current bytes are the after-source.  ``patch`` is applied to
    the file currently on disk, so the usual caller passes a diff against HEAD
    while the root still contains the before-source (or supplies
    ``before_sources`` explicitly).
    """

    root_path = Path(root).resolve()
    before_override = {_normalize_path(k): v for k, v in (before_sources or {}).items()}
    patches: tuple[FilePatch, ...] = ()
    after_override: dict[str, str] = {}
    paths: list[str] = []

    if patch is not None:
        if isinstance(patch, os.PathLike) or (
            isinstance(patch, str) and "\n" not in patch and Path(patch).is_file()
        ):
            patch_text = Path(patch).read_text(encoding="utf-8", errors="replace")
        else:
            patch_text = str(patch)
        patches = parse_unified_diff(patch_text)
        paths = [item.path for item in patches]
    elif isinstance(files, Mapping):
        after_override = {_normalize_path(key): value for key, value in files.items()}
        paths = sorted(after_override)
    elif files is not None:
        paths = [_normalize_path(item) for item in files]
    elif changed_paths is not None:
        paths = [_normalize_path(item) for item in changed_paths]
    else:
        patch_text = _git_diff(root_path)
        if patch_text:
            patches = parse_unified_diff(patch_text)
            paths = [item.path for item in patches]
        else:
            # Last-resort: no git and no explicit targets.  An empty delta is
            # safer than silently verifying every file in the repository.
            paths = []

    patch_by_path = {item.path: item for item in patches}
    changed_files: list[ChangedFile] = []
    for path in sorted(set(paths)):
        file_patch = patch_by_path.get(path)
        disk_before = before_override.get(path)
        if disk_before is None:
            disk_before = _read_text(root_path / path) if (root_path / path).is_file() else ""
        disk_after = after_override.get(
            path, _read_text(root_path / path) if (root_path / path).is_file() else ""
        )
        if file_patch is not None:
            before_source = before_override.get(path, disk_before)
            if file_patch.is_new and path not in before_override:
                before_source = ""
            after_source = apply_hunks(before_source, file_patch.hunks)
            change = file_patch.change
        else:
            before_source = disk_before
            if path in before_override:
                after_source = disk_after
            elif path in after_override:
                after_source = disk_after
                if not before_source:
                    git_before = _git_show(root_path, path, base_ref)
                    before_source = git_before if git_before is not None else ""
            else:
                after_source = disk_after
                if before_source == after_source and path not in before_override:
                    git_before = _git_show(root_path, path, base_ref)
                    if git_before is not None:
                        before_source = git_before
            if before_source == after_source:
                change = "unchanged"
            elif not before_source:
                change = "added"
            elif not after_source:
                change = "deleted"
            else:
                change = "modified"
        functions = list(diff_functions(before_source, after_source, path=path))
        if use_reposearch:
            enriched: list[FunctionSlice] = []
            for function in functions:
                facts = _reposearch_facts(root_path, function)
                enriched.append(
                    FunctionSlice(
                        **{
                            **function.__dict__,
                            "metadata": _freeze(
                                {**dict(function.metadata), **({"reposearch": facts} if facts else {})}
                            ),
                        }
                    )
                )
            functions = enriched
        changed_files.append(
            ChangedFile(
                path=path,
                change=change,
                before_source=before_source,
                after_source=after_source,
                functions=tuple(functions),
                patch=file_patch,
            )
        )

    protected = tuple(file.path for file in changed_files if file.protected)
    metadata = {
        "patch_sha256": None,
        "protected_paths": protected,
        "file_count": len(changed_files),
        "function_count": sum(len(file.functions) for file in changed_files),
    }
    if patches:
        import hashlib

        metadata["patch_sha256"] = hashlib.sha256(
            "\n".join(
                make_unified_diff(item.before_source, item.after_source, item.path) for item in changed_files
            ).encode()
        ).hexdigest()
    return DeltaIR(root=str(root_path), files=tuple(changed_files), metadata=_freeze(metadata))


def module_source(function: FunctionSlice) -> str:
    """Return the function source without relying on a repository checkout."""

    return textwrap.dedent(function.after_source or function.before_source)
