"""Deterministic prompt/symbol and import-centrality localization."""

import os
import re
from pathlib import Path

from ..core.coupling import RepoScanner


def localize(root, prompt, top_k=8):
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
    search_scores = {}
    if os.environ.get("NETRON_REPOSEARCH") == "1":
        from ..search import search_code

        for match in search_code(prompt, root):
            name = match["file_path"]
            search_scores[name] = search_scores.get(name, 0) + match["score"]
    files, tests = [], []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if (
            any(
                p.startswith(".") or p in {"__pycache__", "node_modules", "target"}
                for p in path.relative_to(root).parts
            )
            or path.is_symlink()
        ):
            continue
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
            files.append((lexical + 0.01 * centrality + search_scores.get(relative, 0), relative))
    ranked = [name for _, name in sorted(files, key=lambda item: (-item[0], item[1]))[:top_k]]
    stems = {Path(p).stem for p in ranked}
    related = [
        t
        for t in tests
        if any(
            stem in Path(t).stem or stem in (root / t).read_text(encoding="utf-8", errors="replace")
            for stem in stems
        )
    ]
    return {"editable_paths": ranked, "test_targets": related or tests}
