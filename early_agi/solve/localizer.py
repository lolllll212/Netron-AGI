"""Deterministic prompt/symbol and import-centrality localization."""

import ast
import os
import re
from pathlib import Path

from ..core.coupling import RepoScanner

IGNORED_DIRS = {
    ".netron",
    "__pycache__",
    "build",
    "dist",
    "htmlcov",
    "node_modules",
    "target",
}
GENERIC_STEMS = {"__init__", "cli"}
EXPLICIT_PATH = re.compile(r"(?<![\w./\\-])((?:[\w.\-]+[\\/])*[\w.\-]+\.py)\b")


def _excluded(relative):
    return any(
        part.startswith(".") or part in IGNORED_DIRS or part.endswith(".egg-info")
        for part in Path(relative).parts
    )


def _explicit_paths(prompt):
    found = set()
    for match in EXPLICIT_PATH.finditer(prompt):
        path = match.group(1).replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if path:
            found.add(path.lower())
    return found


def _explicit_score(relative, explicit_paths):
    lower_relative = relative.lower()
    score = 0
    for named in explicit_paths:
        if lower_relative == named:
            score = max(score, 1_000_000)
        elif "/" not in named and Path(lower_relative).name == named:
            score = max(score, 500_000)
        elif lower_relative.endswith("/" + named):
            score = max(score, 750_000)
    return score


def _word_match(word, text):
    # Treat punctuation/underscores as separators so ``cli`` never matches ``client``.
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", text.lower()) is not None


def _import_names(text):
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.lower() for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").lower()
            if module:
                names.add(module)
            names.update(
                f"{module}.{alias.name}".lower() if module else alias.name.lower()
                for alias in node.names
                if alias.name != "*"
            )
    return names


def _imports_source(imports, source):
    module = source[:-3].replace("/", ".").strip(".").lower()
    if module.endswith(".__init__"):
        module = module[: -len(".__init__")]
    stem = Path(source).stem.lower()
    for name in imports:
        bare = name.lstrip(".")
        if bare in (module, stem) or bare.startswith(module + ".") or bare.endswith("." + stem):
            return True
    return False


def localize(root, prompt, top_k=8, max_tests=8):
    root = Path(root)
    graph = RepoScanner(root).scan()
    words = set(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]{2,}", prompt.lower())) - {
        "the",
        "and",
        "fix",
        "with",
        "from",
        "that",
        "should",
    }
    explicit_paths = _explicit_paths(prompt)
    search_scores = {}
    if os.environ.get("NETRON_REPOSEARCH") == "1":
        from ..search import search_code

        for match in search_code(prompt, root):
            name = match["file_path"]
            search_scores[name] = search_scores.get(name, 0) + match["score"]
    files, tests, explicit_sources, explicit_files = [], [], [], []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if _excluded(relative) or path.is_symlink():
            continue
        explicit = _explicit_score(relative, explicit_paths)
        if explicit:
            explicit_files.append(relative)
        if path.name.startswith("test_") or path.name.endswith("_test.py"):
            tests.append(relative)
        elif path.name != "conftest.py":
            text = path.read_text(encoding="utf-8", errors="replace").lower()
            lexical = sum(
                min(10, len(re.findall(r"\b" + re.escape(w) + r"\b", text))) + 3 * (w in relative.lower())
                for w in words
            )
            centrality = sum(
                len(edges) for entity, edges in graph.edges.items() if entity.startswith(relative)
            )
            if explicit:
                explicit_sources.append(relative)
            search = search_scores.get(relative, 0)
            files.append(
                (
                    explicit + lexical + 0.01 * centrality + search,
                    bool(explicit or lexical or search),
                    relative,
                )
            )
    ranked_files = sorted(files, key=lambda item: (-item[0], item[2]))[:top_k]
    ranked = [name for _, _, name in ranked_files]
    if explicit_sources:
        # Explicitly named files are authoritative: only those files and the
        # modules that directly import them may drive test selection.
        named = set(explicit_sources)
        dependents = {
            source
            for source, targets in graph.edges.items()
            if source in graph.modules and any(target in targets for target in named)
        }
        sources = sorted(named | dependents)
    else:
        sources = [name for _, relevant, name in ranked_files if relevant] or ranked
    scored_tests = []
    for test in tests:
        text = (root / test).read_text(encoding="utf-8", errors="replace")
        imports = _import_names(text)
        score = 0
        for source in sources:
            stem = Path(source).stem.lower()
            if source in graph.edges.get(test, {}) or _imports_source(imports, source):
                score += 100
            if _word_match(stem, Path(test).stem):
                score += 40
            if stem not in GENERIC_STEMS:
                hits = len(re.findall(rf"\b{re.escape(stem)}\b", text.lower()))
                if hits:
                    score += 10 + min(10, hits)
        if score:
            scored_tests.append((score, test))
    related = [test for _, test in sorted(scored_tests, key=lambda item: (-item[0], item[1]))[:max_tests]]
    return {
        "editable_paths": ranked,
        "test_targets": related,
        "explicit_paths": sorted(explicit_files),
    }
