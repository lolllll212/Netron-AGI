"""Optional native acceleration with byte-exact pure-Python fallbacks.

The extension is deliberately optional: importing this module must never be a
hard dependency of the deterministic core. Every wrapper keeps the same return
shape and ordering whether ``netron_native`` is installed or not.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Any

__all__ = [
    "NATIVE_AVAILABLE",
    "create_decc_graph",
    "hash_workspace_files",
    "index_repo",
    "python_hash_workspace_files",
    "python_index_repo",
    "python_scan_python_imports",
    "python_search_code",
    "python_search_imports",
    "python_sha256_hex",
    "python_walk_python_files",
    "scan_python_imports",
    "search_code",
    "search_imports",
    "sha256_hex",
    "svd_truncate",
    "thin_svd",
    "walk_python_files",
]

try:  # pragma: no cover - the import branch depends on the build environment
    import netron_native as _native_impl
except (ImportError, OSError):  # pragma: no cover - fallback environment
    _native_impl = None

_REQUIRED_NATIVE = ("hash_workspace_files", "scan_python_imports", "sha256_hex", "walk_python_files")
NATIVE_AVAILABLE = _native_impl is not None and all(hasattr(_native_impl, name) for name in _REQUIRED_NATIVE)


def _normalize_ignore(entry: Any) -> str | None:
    text = str(entry).strip().replace("\\", "/").strip("/")
    while text.startswith("./"):
        text = text[2:]
    if not text or text == ".":
        return None
    return text


def _ignore_sets(ignore_dirs: Iterable[str]) -> tuple[set[str], tuple[str, ...]]:
    components: set[str] = set()
    prefixes: list[str] = []
    for raw in ignore_dirs:
        normalized = _normalize_ignore(raw)
        if normalized is None:
            continue
        if "/" in normalized:
            prefixes.append(normalized)
        else:
            components.add(normalized)
    return components, tuple(prefixes)


def _is_ignored(relative: Path, components: set[str], prefixes: tuple[str, ...]) -> bool:
    if any(part in components for part in relative.parts):
        return True
    posix = relative.as_posix()
    return any(posix == prefix or posix.startswith(prefix + "/") for prefix in prefixes)


def _relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _is_windows_reparse_point(path: Path) -> bool:
    if os.name != "nt":
        return False
    try:
        metadata = path.stat(follow_symlinks=False)
    except OSError:
        return False
    attributes = getattr(metadata, "st_file_attributes", 0)
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _is_link_like_directory(path: Path) -> bool:
    return path.is_symlink() or _is_windows_reparse_point(path)


def _walk_files(root: Path, ignore_dirs: Iterable[str]) -> list[tuple[Path, str]]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"workspace root is not a directory: {root}")
    components, prefixes = _ignore_sets(ignore_dirs)
    found: list[tuple[Path, str]] = []

    def fail(error: OSError) -> None:
        raise error

    for directory, dirs, names in os.walk(root, topdown=True, followlinks=False, onerror=fail):
        current = Path(directory)
        relative_dir = current.relative_to(root)
        kept: list[str] = []
        for name in dirs:
            candidate = current / name
            if _is_ignored(relative_dir / name, components, prefixes):
                continue
            if _is_link_like_directory(candidate):
                continue
            kept.append(name)
        dirs[:] = sorted(kept)
        for name in sorted(names):
            path = current / name
            if path.is_symlink() or not path.is_file():
                continue
            found.append((path, _relative_posix(path, root)))
    found.sort(key=lambda item: item[1])
    return found


def python_hash_workspace_files(
    root: str | os.PathLike[str], ignore_dirs: Iterable[str] = ()
) -> list[tuple[str, str, int]]:
    """Pure-Python reference for the native workspace hash kernel."""
    results: list[tuple[str, str, int]] = []
    for path, relative in _walk_files(Path(root), ignore_dirs):
        data = path.read_bytes()
        canonical = data.replace(b"\r\n", b"\n")
        results.append((relative, hashlib.sha256(canonical).hexdigest(), len(canonical)))
    return results


def python_walk_python_files(
    root: str | os.PathLike[str], ignore_dirs: Iterable[str] = (), max_files: int = 0
) -> tuple[list[str], bool]:
    """Pure-Python bounded enumeration of ``.py`` paths."""
    paths = [relative for _, relative in _walk_files(Path(root), ignore_dirs) if relative.endswith(".py")]
    limit = max(0, int(max_files))
    truncated = limit > 0 and len(paths) > limit
    if truncated:
        paths = paths[:limit]
    return paths, truncated


def _skip_string(source: str, start: int) -> int:
    quote = source[start]
    length = len(source)
    triple = start + 2 < length and source[start + 1] == quote and source[start + 2] == quote
    index = start + (3 if triple else 1)
    while index < length:
        char = source[index]
        if char == "\\":
            index += 2
            continue
        if triple:
            if source[index : index + 3] == quote * 3:
                return index + 3
        elif char == quote:
            return index + 1
        elif char in "\r\n":
            return index
        index += 1
    return length


def _is_identifier_start(char: str) -> bool:
    return char == "_" or char.isalpha()


def _is_identifier_continue(char: str) -> bool:
    return char == "_" or char.isalnum()


def _tokenize(source: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    index = 0
    length = len(source)
    bracket_depth = 0
    while index < length:
        char = source[index]
        if char not in "\r\n" and char.isspace():
            index += 1
            continue
        if char == "\\":
            if index + 1 < length and source[index + 1] == "\r":
                if index + 2 < length and source[index + 2] == "\n":
                    index += 3
                else:
                    index += 2
                continue
            if index + 1 < length and source[index + 1] == "\n":
                index += 2
                continue
            index += 1
            continue
        if char == "#":
            while index < length and source[index] not in "\r\n":
                index += 1
            continue
        if char in "'\"":
            index = _skip_string(source, index)
            continue
        if char in "\r\n":
            if char == "\r" and index + 1 < length and source[index + 1] == "\n":
                index += 2
            else:
                index += 1
            if bracket_depth == 0:
                tokens.append(("newline", "\n"))
            continue
        if char in "([{":
            bracket_depth += 1
            index += 1
            continue
        if char in ")]}":
            bracket_depth = max(0, bracket_depth - 1)
            index += 1
            continue
        if char == ".":
            tokens.append(("dot", char))
            index += 1
            continue
        if char == ",":
            tokens.append(("comma", char))
            index += 1
            continue
        if char == "*":
            tokens.append(("star", char))
            index += 1
            continue
        if char == ";":
            if bracket_depth == 0:
                tokens.append(("semi", char))
            index += 1
            continue
        if char == ":":
            if bracket_depth == 0:
                tokens.append(("colon", char))
            index += 1
            continue
        if _is_identifier_start(char):
            start = index
            index += 1
            while index < length and _is_identifier_continue(source[index]):
                index += 1
            tokens.append(("word", source[start:index]))
            continue
        if bracket_depth == 0:
            tokens.append(("other", char))
        index += 1
    return tokens


def _read_dotted(tokens: list[tuple[str, str]], index: int) -> tuple[str, int]:
    module: list[str] = []
    saw_word = False
    while index < len(tokens):
        kind, value = tokens[index]
        if kind == "dot":
            module.append(".")
            index += 1
            continue
        if kind == "word" and (not saw_word or "".join(module).endswith(".")):
            if value == "as":
                break
            module.append(value)
            saw_word = True
            index += 1
            continue
        if kind == "word" and value == "as":
            break
        break
    return "".join(module), index


def _parse_import_statement(tokens: list[tuple[str, str]], start: int, imports: list[str]) -> int:
    index = start + 1
    while True:
        while index < len(tokens) and tokens[index][0] == "comma":
            index += 1
        if index >= len(tokens) or tokens[index][0] in {"newline", "semi"}:
            break
        if tokens[index] == ("word", "as"):
            index += 2
            continue
        module, index = _read_dotted(tokens, index)
        if module and module != ".":
            imports.append(module)
        if index < len(tokens) and tokens[index] == ("word", "as"):
            index += 2
        if index < len(tokens) and tokens[index][0] == "comma":
            index += 1
            continue
        while index < len(tokens) and tokens[index][0] not in {"comma", "newline", "semi"}:
            index += 1
        if index < len(tokens) and tokens[index][0] == "comma":
            index += 1
            continue
        break
    return index


def _parse_from_statement(tokens: list[tuple[str, str]], start: int, imports: list[str]) -> int:
    index = start + 1
    module: list[str] = []
    while index < len(tokens):
        kind, value = tokens[index]
        if kind == "word" and value == "import":
            break
        if kind == "word":
            module.append(value)
            index += 1
            continue
        if kind == "dot":
            module.append(".")
            index += 1
            continue
        if kind in {"newline", "semi"}:
            break
        index += 1
    joined = "".join(module)
    if joined:
        imports.append(joined)
    while index < len(tokens) and tokens[index][0] not in {"newline", "semi"}:
        index += 1
    return index


def _extract_imports(source: str) -> list[str]:
    tokens = _tokenize(source)
    imports: list[str] = []
    index = 0
    while index < len(tokens):
        if tokens[index] == ("word", "import"):
            index = _parse_import_statement(tokens, index, imports)
        elif tokens[index] == ("word", "from"):
            index = _parse_from_statement(tokens, index, imports)
        else:
            index += 1
    return sorted(set(imports))


def python_scan_python_imports(
    root: str | os.PathLike[str], ignore_dirs: Iterable[str] = ()
) -> dict[str, list[str]]:
    """Pure-Python reference for the native import scanner."""
    result: dict[str, list[str]] = {}
    for path, relative in _walk_files(Path(root), ignore_dirs):
        if not relative.endswith(".py"):
            continue
        source = path.read_bytes().decode("utf-8", errors="replace")
        result[relative] = _extract_imports(source)
    return dict(sorted(result.items()))


def python_sha256_hex(data: bytes, canonicalize: bool = False) -> str:
    """Pure-Python SHA-256 used by the cold sink when the extension is absent."""
    raw = bytes(data)
    if canonicalize:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def hash_workspace_files(
    root: str | os.PathLike[str], ignore_dirs: Iterable[str] = ()
) -> list[tuple[str, str, int]]:
    """Hash workspace files with the native kernel when it is available."""
    ignored = [str(item) for item in ignore_dirs]
    if NATIVE_AVAILABLE:
        return [
            (str(relative), str(digest), int(size))
            for relative, digest, size in _native_impl.hash_workspace_files(os.fspath(root), ignored)
        ]
    return python_hash_workspace_files(root, ignored)


def walk_python_files(
    root: str | os.PathLike[str], ignore_dirs: Iterable[str] = (), max_files: int = 0
) -> tuple[list[str], bool]:
    """Enumerate ``.py`` paths without reading file contents."""
    ignored = [str(item) for item in ignore_dirs]
    limit = max(0, int(max_files))
    if NATIVE_AVAILABLE:
        paths, truncated = _native_impl.walk_python_files(os.fspath(root), ignored, limit)
        return [str(path) for path in paths], bool(truncated)
    return python_walk_python_files(root, ignored, limit)


def scan_python_imports(
    root: str | os.PathLike[str], ignore_dirs: Iterable[str] = ()
) -> dict[str, list[str]]:
    """Scan Python imports with the native kernel when it is available."""
    ignored = [str(item) for item in ignore_dirs]
    if NATIVE_AVAILABLE:
        scanned = _native_impl.scan_python_imports(os.fspath(root), ignored)
        return {str(path): sorted({str(name) for name in names}) for path, names in sorted(scanned.items())}
    return python_scan_python_imports(root, ignored)


def sha256_hex(data: bytes, canonicalize: bool = False) -> str:
    """SHA-256 bytes through the native kernel, or hashlib when unavailable."""
    if NATIVE_AVAILABLE:
        return str(_native_impl.sha256_hex(bytes(data), bool(canonicalize)))
    return python_sha256_hex(data, canonicalize)


# Short aliases for tests and downstream callers that prefer the private form.
_python_hash_workspace_files = python_hash_workspace_files
_python_scan_python_imports = python_scan_python_imports
_python_sha256_hex = python_sha256_hex
_python_walk_python_files = python_walk_python_files


def svd_truncate(matrix, chi):
    """Thin factors and discarded energy, with automatic NumPy fallback.

    Old Phase-1 extensions remain usable; missing Phase-2 symbols are not fatal.
    Native failures fall back to the historical NumPy solver. No native imports
    of NumPy's C ABI are required.
    """
    import operator

    import numpy as np

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("expected a finite 2-D matrix")
    if isinstance(chi, (bool, np.bool_)):
        raise ValueError("chi must be an integer >= 1")
    try:
        chi = operator.index(chi)
    except TypeError as exc:
        raise ValueError("chi must be an integer >= 1") from exc
    if chi < 1:
        raise ValueError("chi must be an integer >= 1")
    rows, cols = values.shape
    rank = min(rows, cols, chi)
    if NATIVE_AVAILABLE and hasattr(_native_impl, "svd_truncate"):
        try:
            u, s, vt, error = _native_impl.svd_truncate(values.ravel().tolist(), rows, cols, chi)
            u = np.asarray(u).reshape(rows, rank)
            s = np.asarray(s)
            vt = np.asarray(vt).reshape(rank, cols)
            if (
                s.shape != (rank,)
                or not all(np.all(np.isfinite(x)) for x in (u, s, vt, error))
                or np.any(s < 0)
                or np.any(np.diff(s) > 0)
                or not 0 <= float(error) <= 1
            ):
                raise ValueError("invalid native SVD factors")
            return u, s, vt, float(error)
        except (ValueError, RuntimeError, OverflowError, MemoryError):
            pass
    u, s, vt = np.linalg.svd(values, full_matrices=False)
    scale = float(s[0]) if s.size else 0.0
    normalized = s / scale if scale else s
    total = float(normalized @ normalized)
    kept = float(normalized[:rank] @ normalized[:rank])
    error = max(0.0, 1.0 - min(1.0, kept / total)) if total else 0.0
    return u[:, :rank], s[:rank], vt[:rank], error


def thin_svd(matrix):
    """Compatibility SVD seam; fallback factors are exactly NumPy's factors."""
    import numpy as np

    values = np.asarray(matrix, dtype=np.float64)
    if not NATIVE_AVAILABLE or not hasattr(_native_impl, "svd_truncate"):
        return np.linalg.svd(values, full_matrices=False)
    u, s, vt, _ = svd_truncate(values, max(1, min(values.shape)))
    return u, s, vt


def python_index_repo(root, incremental=False):
    from .search.engine import index

    return index(root, incremental)


def index_repo(root, incremental=False):
    from .search.engine import index

    loader = None
    if _native_impl is not None and hasattr(_native_impl, "reposearch_index_repo"):
        import json

        def loader(path, incremental):
            return json.loads(_native_impl.reposearch_index_repo(path, incremental))

    return index(root, incremental, loader)


def python_search_code(query, root, mode="fts", limit=20):
    from .search.engine import search

    return search(query, root, mode, limit)


def search_code(query, root, mode="fts", limit=20):
    from .search.engine import search

    scorer = None
    if _native_impl is not None and hasattr(_native_impl, "reposearch_bm25"):
        import json

        def scorer(documents, terms):
            return json.loads(_native_impl.reposearch_bm25(json.dumps(documents), terms))

    return search(query, root, mode, limit, scorer)


def create_decc_graph(
    row_ptr,
    col_dst,
    logit,
    conductance,
    importance=None,
    eligibility=None,
    node_temp=None,
    config=None,
    *,
    force_python: bool = False,
):
    """Create a resident C99 CSR DeccGraph or its exact pure-Python fallback."""
    if not force_python and NATIVE_AVAILABLE and hasattr(_native_impl, "DeccGraph"):
        cfg_dict = (
            config.as_dict() if hasattr(config, "as_dict") else (dict(config) if config is not None else None)
        )
        return _native_impl.DeccGraph(
            [int(x) for x in row_ptr],
            [int(x) for x in col_dst],
            [float(x) for x in logit],
            [float(x) for x in conductance],
            [float(x) for x in importance] if importance is not None else None,
            [float(x) for x in eligibility] if eligibility is not None else None,
            [float(x) for x in node_temp] if node_temp is not None else None,
            cfg_dict,
        )
    from .core.decc import PyDeccGraph

    return PyDeccGraph(
        row_ptr,
        col_dst,
        logit,
        conductance,
        importance=importance,
        eligibility=eligibility,
        node_temp=node_temp,
        config=config,
    )


def python_search_imports(module, root):
    return python_search_code(module, root, "imports")


def search_imports(module, root):
    return search_code(module, root, "imports")
