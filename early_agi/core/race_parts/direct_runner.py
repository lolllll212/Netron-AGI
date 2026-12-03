"""Conservative opt-in smoke runner. Never a full-regression verifier."""

from __future__ import annotations

import ast
import importlib.util
import sys
import traceback
import unittest
from pathlib import Path


def eligible(root, targets, environment):
    """Only explicit file targets and a deliberately narrow static subset.

    Inspect repository Python dependencies too: absence of fixtures on the test
    signature alone does not exclude imported pytest behavior. Unknown constructs
    select pytest rather than executing a partial/incorrect collection.
    """
    root = Path(root).resolve()
    if not targets or any(environment.get(k) for k in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")):
        return None
    selected = []
    try:
        # Configuration can change collection rules or supply plugins/fixtures.
        if any((root / p).exists() for p in ("pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini")):
            return None
        files = list(root.rglob("*.py"))
        if len(files) > 500:
            return None
        for path in files:
            if path.is_symlink() or path.name == "conftest.py":
                return None
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in {"pytest", "__import__", "exec", "eval"}:
                    return None
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = (
                        [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    )
                    if any(n.split(".")[0] in {"pytest", "_pytest", "importlib"} for n in names):
                        return None
        for target in targets:
            path = (root / target).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.suffix != ".py":
                return None
            if any(parent.is_symlink() for parent in (root / target).parents if parent != root.parent):
                return None
            if not (path.name.startswith("test_") or path.name.endswith("_test.py")):
                return None
            tree = ast.parse(path.read_text(encoding="utf-8"))
            found = 0
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                if (
                    isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    continue
                if isinstance(node, ast.FunctionDef):
                    if (
                        not node.name.startswith("test_")
                        or node.decorator_list
                        or node.args.args
                        or node.args.posonlyargs
                        or node.args.kwonlyargs
                        or node.args.vararg
                        or node.args.kwarg
                    ):
                        return None
                    if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)) for n in ast.walk(node)):
                        return None
                    found += 1
                elif isinstance(node, ast.ClassDef):
                    if (
                        node.decorator_list
                        or node.keywords
                        or len(node.bases) != 1
                        or ast.unparse(node.bases[0]) != "unittest.TestCase"
                    ):
                        return None
                    for method in node.body:
                        if (
                            not isinstance(method, ast.FunctionDef)
                            or not method.name.startswith("test_")
                            or method.decorator_list
                        ):
                            return None
                        if (
                            [a.arg for a in method.args.args] != ["self"]
                            or method.args.posonlyargs
                            or method.args.kwonlyargs
                            or method.args.vararg
                            or method.args.kwarg
                        ):
                            return None
                    found += len(node.body)
                else:
                    return None
            if not found:
                return None
            selected.append(path)
    except (OSError, ValueError, SyntaxError, RecursionError):
        return None
    return selected


def run(files):
    """Execute eligible plain/unittest tests; caller captures output and purges modules."""
    suite = unittest.TestSuite()
    try:
        for index, path in enumerate(files):
            name = f"_netron_direct_{index}"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            for value in vars(module).values():
                if (
                    isinstance(value, type)
                    and value.__module__ == name
                    and issubclass(value, unittest.TestCase)
                ):
                    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(value))
                elif (
                    callable(value)
                    and getattr(value, "__module__", None) == name
                    and getattr(value, "__name__", "").startswith("test_")
                ):
                    suite.addTest(unittest.FunctionTestCase(value))
        result = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
        return 0 if result.wasSuccessful() else 1
    except BaseException:
        traceback.print_exc()
        return 2
