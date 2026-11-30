"""Deterministic, real multi-file Python repair fixtures.

Each fixture writes a tiny repository with pytest files, then exposes two or more
full-file candidate patches. The first candidate is deliberately incomplete; the
golden candidate fixes both sides of a cross-module bug. Needle-moving test files
and conftest are never in the editable allowlist.
"""

from __future__ import annotations

from ..contracts import FileEdit
from .models import BugFixture


def perturb_fixture(fixture: BugFixture) -> BugFixture:
    """Alpha-rename the same repair/test contract without added prompt advice.

    Keep original literal values, assertions and test count. The v1 arithmetic
    encodings and asymmetric extra edge tests are intentionally not carried on.
    """
    import ast
    from dataclasses import replace

    files = fixture.files
    trees = [ast.parse(source) for path, source in files if path.endswith(".py")]
    names = {
        node.name
        for tree in trees
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith(("__", "test_"))
    }
    mapping = {name: f"p2_{name}" for name in sorted(names)}
    # Rename local bindings only when they cannot also denote a parameter,
    # import, public field or definition. This avoids changing keyword APIs.
    import builtins

    nodes = [node for tree in trees for node in ast.walk(tree)]
    protected = set(dir(builtins)) | names
    protected.update(n.arg for n in nodes if isinstance(n, ast.arg))
    protected.update(n.attr for n in nodes if isinstance(n, ast.Attribute))
    protected.update(n.name for n in nodes if isinstance(n, ast.ClassDef))
    protected.update(n.arg for n in nodes if isinstance(n, ast.keyword) and n.arg)
    protected.update(
        a.asname or a.name.split(".")[0]
        for n in nodes
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in n.names
    )
    locals_ = {
        n.id
        for fn in nodes
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        for n in ast.walk(fn)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    mapping.update({name: f"p2v_{name}" for name in sorted(locals_ - protected)})

    class Perturb(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Name(id=mapping.get(node.id, node.id), ctx=node.ctx), node)

        def visit_Attribute(self, node):
            self.generic_visit(node)
            node.attr = mapping.get(node.attr, node.attr)
            return node

        def visit_ImportFrom(self, node):
            for alias in node.names:
                alias.name = mapping.get(alias.name, alias.name)
                if alias.asname:
                    alias.asname = mapping.get(alias.asname, alias.asname)
            return node

        def visit_FunctionDef(self, node):
            node.name = mapping.get(node.name, node.name)
            return self.generic_visit(node)

        visit_AsyncFunctionDef = visit_FunctionDef

    def transform(source):
        return ast.unparse(ast.fix_missing_locations(Perturb().visit(ast.parse(source)))) + "\n"

    return replace(
        fixture,
        id=fixture.id + "__perturbed",
        task=fixture.task,
        files=tuple((path, transform(source) if path.endswith(".py") else source) for path, source in files),
        candidates=tuple(
            replace(
                candidate,
                edits=tuple(FileEdit(edit.path, transform(edit.content)) for edit in candidate.edits),
            )
            for candidate in fixture.candidates
        ),
        probe_hint="",
    )
