"""Differential parity between ``netron_native`` and its Python fallback."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pytest

from early_agi import _native
from early_agi.core.coupling import IGNORED_DIRS

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ONLY = pytest.mark.skipif(
    not _native.NATIVE_AVAILABLE, reason="netron_native extension is not installed"
)


def _native_root(root: Path) -> str:
    """Use Windows separators where the host understands them."""
    text = os.fspath(root)
    if os.name == "nt":
        return text.replace("/", "\\")
    return text


def _build_tree(root: Path) -> None:
    (root / "pkg" / "sub").mkdir(parents=True)
    (root / "empty" / "deeper").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "alpha.py").write_text(
        "import os\r\nimport sys as system\r\nfrom pkg.beta import value\r\n\r\n"
        "def alpha():\r\n    return os.getpid() + value\r\n",
        encoding="utf-8",
        newline="",
    )
    (root / "pkg" / "beta.py").write_text(
        "# import ignored_comment\n"
        '"""from ignored_docstring import nope"""\n'
        "from . import alpha\n"
        "from .sub import (\n"
        "    helper,\n"
        "    other,\n"
        ")\n"
        "\n"
        "def beta():\n"
        "    return alpha.alpha()\n",
        encoding="utf-8",
    )
    (root / "pkg" / "sub" / "helper.py").write_text(
        "import json, pathlib\nfrom pkg import alpha as a\n", encoding="utf-8"
    )
    (root / "plain.txt").write_bytes(b"first\r\nsecond\r\n")
    (root / "lf.txt").write_bytes(b"first\nsecond\n")
    (root / "ignored" / "nested").mkdir(parents=True)
    (root / "ignored" / "nested" / "skip.py").write_text("import should_not_appear\n")
    (root / "pkg" / ".hidden").write_text("import still_visible\n", encoding="utf-8")


def test_hash_parity_crlf_empty_and_ignored_dirs(tmp_path: Path) -> None:
    _build_tree(tmp_path)
    ignored = ["ignored", ".git", "__pycache__"]

    expected = _native.python_hash_workspace_files(tmp_path, ignored)
    assert expected == _native.python_hash_workspace_files(_native_root(tmp_path), ignored)
    assert all("\\" not in path and path == path.replace("\\", "/") for path, _, _ in expected)
    assert all(path != "" and not path.startswith("/") for path, _, _ in expected)
    assert not any(path.startswith("ignored/") for path, _, _ in expected)
    assert not any(path.startswith("empty/") for path, _, _ in expected)

    hashes = {path: digest for path, digest, _ in expected}
    sizes = {path: size for path, _, size in expected}
    canonical = b"first\nsecond\n"
    assert hashes["plain.txt"] == hashlib.sha256(canonical).hexdigest()
    assert hashes["lf.txt"] == hashlib.sha256(canonical).hexdigest()
    assert sizes["plain.txt"] == len(canonical)
    assert sizes["lf.txt"] == len(canonical)
    assert "pkg/.hidden" in hashes, "hidden files are part of a workspace"

    if _native.NATIVE_AVAILABLE:
        native = _native.hash_workspace_files(_native_root(tmp_path), ignored)
        assert native == expected


@NATIVE_ONLY
def test_hash_parity_uses_forward_slashes_for_windows_paths(tmp_path: Path) -> None:
    nested = tmp_path / "one" / "two"
    nested.mkdir(parents=True)
    (nested / "file.txt").write_bytes(b"x\r\ny")
    relative = _native.hash_workspace_files(_native_root(tmp_path), [])[0][0]
    assert relative == "one/two/file.txt"
    assert "\\" not in relative


def test_scan_imports_parity_and_noise_rejection(tmp_path: Path) -> None:
    _build_tree(tmp_path)
    ignored = ["ignored", "__pycache__"]

    expected = _native.python_scan_python_imports(tmp_path, ignored)
    assert expected == _native.python_scan_python_imports(_native_root(tmp_path), ignored)
    assert list(expected) == sorted(expected)
    assert expected["pkg/alpha.py"] == ["os", "pkg.beta", "sys"]
    assert expected["pkg/beta.py"] == [".", ".sub"]
    assert expected["pkg/sub/helper.py"] == ["json", "pathlib", "pkg"]
    assert "ignored/nested/skip.py" not in expected
    assert "plain.txt" not in expected

    if _native.NATIVE_AVAILABLE:
        native = _native.scan_python_imports(_native_root(tmp_path), ignored)
        assert native == expected


def test_wrappers_fall_back_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _build_tree(tmp_path)
    ignored = ["ignored"]
    expected_hash = _native.python_hash_workspace_files(tmp_path, ignored)
    expected_scan = _native.python_scan_python_imports(tmp_path, ignored)

    monkeypatch.setattr(_native, "NATIVE_AVAILABLE", False)
    assert _native.hash_workspace_files(_native_root(tmp_path), ignored) == expected_hash
    assert _native.scan_python_imports(_native_root(tmp_path), ignored) == expected_scan
    assert _native.sha256_hex(b"a\r\nb", canonicalize=True) == hashlib.sha256(b"a\nb").hexdigest()


@NATIVE_ONLY
def test_opt_in_timing_comparison_on_repository() -> None:
    ignored = sorted(IGNORED_DIRS | {".venv-313", "tmp-live"})

    # Warm the filesystem cache so this compares kernels, not first-touch I/O.
    _native.python_hash_workspace_files(REPO_ROOT, ignored)
    native_start = time.perf_counter()
    native = _native.hash_workspace_files(REPO_ROOT, ignored)
    native_elapsed = time.perf_counter() - native_start
    python_start = time.perf_counter()
    expected = _native.python_hash_workspace_files(REPO_ROOT, ignored)
    python_elapsed = time.perf_counter() - python_start

    assert native == expected
    # Generous bound: CI hosts can be noisy, but a pathological regression still fails.
    assert native_elapsed <= python_elapsed * 4.0 + 0.5, (
        f"native hash took {native_elapsed:.3f}s vs fallback {python_elapsed:.3f}s"
    )
