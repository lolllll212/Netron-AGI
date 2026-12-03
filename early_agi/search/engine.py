"""Deterministic persisted search engine, shared schemas for optional Rust parsing."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

VERSION = 1
EXCLUDED = {".git", ".netron", "__pycache__", "node_modules", "target", "build", "dist", "htmlcov"}


def excluded(parts):
    return any(p in EXCLUDED or p.startswith(".venv") or p.endswith(".egg-info") for p in parts)


def tokens(text):
    found = []
    for word in re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+", text):
        found.append(word.lower())
        parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\b|_)|[A-Z]?[a-z]+|[0-9]+", word)
        if len(parts) > 1:
            found.extend(p.lower() for p in parts)
    return found


def linklike(path):
    metadata = path.lstat()
    return path.is_symlink() or bool(getattr(metadata, "st_file_attributes", 0) & 0x400)


def state_dir(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("repository must be a directory")
    state = root / ".netron" / "index"
    for path in (root / ".netron", state):
        if path.is_symlink() or (path.exists() and linklike(path)) or (path.exists() and not path.is_dir()):
            raise ValueError("index path must be an ordinary directory")
        path.mkdir(exist_ok=True)
    return root, state


@contextmanager
def locked(state):
    lock = state / "writer.lock"
    start = time.monotonic()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if time.monotonic() - start > 10:
                raise TimeoutError(
                    "index is locked; remove stale writer.lock only after writer exits"
                ) from None
            time.sleep(0.01)
    try:
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


def atomic_json(path, data):
    if path.is_symlink() or (path.exists() and linklike(path)):
        raise ValueError("index files may not be symlinks")
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix="index-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_json(path, default):
    if path.is_symlink() or (path.exists() and linklike(path)):
        raise ValueError("index files may not be symlinks")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def walk(root):
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not excluded((d,)) and not linklike(Path(directory) / d))
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix == ".py" and not linklike(path) and not excluded((name,)):
                yield path


def dotted(relative):
    parts = relative[:-3].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def parse(source):
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return {"calls": [], "symbols": [], "imports": [], "valid": False}
    calls, symbols, imports = [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name):
                calls.append({"name": name, "line_number": node.lineno})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append({"name": node.name, "line_number": node.lineno})
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append({"text": ast.unparse(node), "line_number": node.lineno})
    return {
        "calls": sorted(calls, key=lambda n: (n["line_number"], n["name"])),
        "symbols": sorted(symbols, key=lambda n: (n["line_number"], n["name"])),
        "imports": sorted(imports, key=lambda n: (n["line_number"], n["text"])),
        "valid": True,
    }


def resolve_imports(relative, facts):
    result = []
    package = relative[:-3].split("/")[:-1]
    if relative.endswith("/__init__.py"):
        package = relative.split("/")[:-1]
    for fact in facts:
        try:
            statement = ast.parse(fact["text"]).body[0]
        except (SyntaxError, IndexError):
            continue
        if isinstance(statement, ast.Import):
            names = [n.name for n in statement.names]
        elif isinstance(statement, ast.ImportFrom):
            if statement.level:
                if statement.level > len(package):
                    continue
                base = package[: len(package) - statement.level + 1]
            else:
                base = []
            if statement.module:
                base += statement.module.split(".")
            module = ".".join(base)
            names = [module] if module else []
            names += [".".join([*base, n.name]) for n in statement.names if n.name != "*"]
        else:
            continue
        result.extend({"module": name, "line_number": fact["line_number"]} for name in names)
    return sorted(result, key=lambda n: (n["line_number"], n["module"]))


def index(root, incremental=False, native_loader=None):
    root, state = state_dir(root)
    with locked(state):
        previous = read_json(state / "index.json", {})
        old = previous.get("files", {}) if incremental and previous.get("version") == VERSION else {}
        raw = native_loader(str(root), incremental) if native_loader else None
        entries, indexed, skipped = {}, 0, 0
        candidates = (
            [(root / name, item) for name, item in raw["files"].items()]
            if raw
            else [(p, None) for p in walk(root)]
        )
        for path, native in candidates:
            relative = path.relative_to(root).as_posix()
            stat = path.stat()
            stamp = (
                native["stamp"]
                if native
                else [stat.st_size, stat.st_mtime_ns // 1_000_000_000, stat.st_mtime_ns % 1_000_000_000]
            )
            if relative in old and old[relative]["stamp"] == stamp:
                entries[relative] = old[relative]
                skipped += 1
                continue
            source = native["source"] if native else path.read_text(encoding="utf-8", errors="replace")
            facts = native["facts"] if native else parse(source)
            entries[relative] = {
                "stamp": stamp,
                "source": source,
                "calls": facts["calls"],
                "symbols": facts["symbols"],
                "valid": facts["valid"],
                "imports": resolve_imports(relative, facts["imports"]),
                "terms": [tokens(line) for line in source.splitlines()],
            }
            indexed += 1
        # Derived snapshots first, authoritative generation last. Readers use only
        # index.json, so interruption cannot expose mixed cache generations.
        atomic_json(
            state / "ast_cache.json",
            {p: {k: v[k] for k in ("calls", "symbols", "valid")} for p, v in entries.items()},
        )
        atomic_json(state / "import_graph.json", {p: v["imports"] for p, v in entries.items()})
        atomic_json(state / "fts_cache.json", {p: v["terms"] for p, v in entries.items()})
        atomic_json(state / "index.json", {"version": VERSION, "files": entries})
        return {
            "files_indexed": indexed,
            "files_skipped": skipped,
            "files_deleted": len(set(old) - entries.keys()),
            "files_total": len(entries),
        }


def snapshot(root):
    _, state = state_dir(root)
    return read_json(state / "index.json", {}).get("files", {})


def hit(path, entry, line, score):
    lines = entry["source"].splitlines()
    start = max(0, min(line - 2, len(lines) - 3))
    return {
        "file_path": path,
        "line_number": line,
        "snippet": "\n".join(lines[start : start + 3]),
        "score": round(score, 8),
    }


def search(query, root, mode="fts", limit=20, scorer=None):
    if mode not in {"fts", "ast", "imports"}:
        raise ValueError("mode must be fts, ast or imports")
    if type(limit) is not int or not 0 <= limit <= 1000 or not isinstance(query, str) or len(query) > 4096:
        raise ValueError("invalid query/limit")
    files = snapshot(root)
    hits = []
    if mode == "imports":
        module = query.strip().replace("/", ".").removesuffix(".py").strip(".")
        if module:
            for path, entry in files.items():
                for line in sorted(
                    {
                        n["line_number"]
                        for n in entry["imports"]
                        if n["module"] == module or n["module"].startswith(module + ".")
                    }
                ):
                    hits.append(hit(path, entry, line, 1))
    elif mode == "ast":
        clauses = re.split(r"\s+AND\s+", query.strip())
        matches = [re.fullmatch(r"func_call\(\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\)", q) for q in clauses]
        if not all(matches):
            return []
        names = {m[1] for m in matches}
        for path, entry in files.items():
            if names <= {n["name"] for n in entry["calls"]}:
                for line in sorted({n["line_number"] for n in entry["calls"] if n["name"] in names}):
                    hits.append(hit(path, entry, line, 1))
    else:
        terms = set(tokens(query))
        documents = [
            (path, i + 1, Counter(line))
            for path, entry in sorted(files.items())
            for i, line in enumerate(entry["terms"])
            if line
        ]
        n = len(documents)
        if not terms or not n:
            return []
        if scorer:
            scores = scorer(documents, sorted(terms))
            hits.extend(hit(path, files[path], line, score) for path, line, score in scores)
        else:
            average = sum(sum(c.values()) for _, _, c in documents) / n
            frequencies = {t: sum(t in c for _, _, c in documents) for t in terms}
            for path, line, counts in documents:
                score = 0
                length = sum(counts.values())
                for term in sorted(terms):
                    frequency = counts[term]
                    if frequency:
                        idf = math.log(1 + (n - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
                        score += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / average))
                if score:
                    hits.append(hit(path, files[path], line, score))
    return sorted(hits, key=lambda h: (-h["score"], h["file_path"], h["line_number"]))[:limit]
