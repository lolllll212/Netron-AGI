"""Differential parity between ``netron_native`` and its Python fallback."""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

import pytest

from early_agi import _native
from early_agi.core.coupling import IGNORED_DIRS, RepoScanner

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
    (root / "blob.bin").write_bytes(b"\x00bin\r\none\rtwo\nthree\r\n\xff")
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
    binary = b"\x00bin\none\rtwo\nthree\n\xff"
    assert hashes["blob.bin"] == hashlib.sha256(binary).hexdigest()
    assert sizes["blob.bin"] == len(binary)
    assert "pkg/.hidden" in hashes, "hidden files are part of a workspace"

    if _native.NATIVE_AVAILABLE:
        native = _native.hash_workspace_files(_native_root(tmp_path), ignored)
        assert native == expected


def _symlink_or_skip(target: Path, link: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks are unavailable on this host: {exc}")


def test_symlinks_broken_links_and_loops_are_never_followed(tmp_path: Path) -> None:
    _build_tree(tmp_path)
    _symlink_or_skip(tmp_path / "plain.txt", tmp_path / "linked.txt")
    _symlink_or_skip(tmp_path / "pkg" / "alpha.py", tmp_path / "linked.py")
    _symlink_or_skip(tmp_path / "missing.txt", tmp_path / "broken.txt")
    _symlink_or_skip(tmp_path, tmp_path / "loop", directory=True)

    expected = _native.python_hash_workspace_files(tmp_path, ["ignored"])
    paths = {path for path, _, _ in expected}
    assert "linked.txt" not in paths
    assert "linked.py" not in paths
    assert "broken.txt" not in paths
    assert not any(path.startswith("loop/") for path in paths)

    scanned = _native.python_scan_python_imports(tmp_path, ["ignored"])
    assert "linked.py" not in scanned
    if _native.NATIVE_AVAILABLE:
        assert _native.hash_workspace_files(_native_root(tmp_path), ["ignored"]) == expected
        assert _native.scan_python_imports(_native_root(tmp_path), ["ignored"]) == scanned


def test_windows_junction_loops_are_not_followed(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("junctions are Windows-only")
    _build_tree(tmp_path)
    link = tmp_path / "junction-loop"
    created = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if created.returncode != 0 or not link.is_dir():
        pytest.skip(f"cannot create a junction on this host: {created.stderr or created.stdout}")

    expected = _native.python_hash_workspace_files(tmp_path, ["ignored"])
    paths = {path for path, _, _ in expected}
    assert not any(path.startswith("junction-loop/") for path in paths)
    scanned = _native.python_scan_python_imports(tmp_path, ["ignored"])
    assert not any(path.startswith("junction-loop/") for path in scanned)
    if _native.NATIVE_AVAILABLE:
        assert _native.hash_workspace_files(_native_root(tmp_path), ["ignored"]) == expected
        assert _native.scan_python_imports(_native_root(tmp_path), ["ignored"]) == scanned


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


def test_scan_imports_handles_multiline_relative_and_conditional_edges(tmp_path: Path) -> None:
    _build_tree(tmp_path)
    edge = tmp_path / "edge"
    edge.mkdir()
    (edge / "relative.py").write_text(
        "from .sibling import thing\nfrom ..parent import other\nimport pkg.sub as alias\n",
        encoding="utf-8",
    )
    (edge / "optional.py").write_text(
        "try:\n    import optional_dep\nexcept ImportError:\n    optional_dep = None\n",
        encoding="utf-8",
    )
    (edge / "multiline.py").write_text(
        "from pkg.sub import (\n    one,\n    two as three,\n)\n"
        "import os, sys as system\nfrom pkg import submod\n",
        encoding="utf-8",
    )
    (edge / "noise.py").write_text(
        '"""import fake_doc\nfrom fake_doc import nope"""\n'
        "# import fake_comment\n"
        "import real\n"
        'value = "from fake_string import y"\n',
        encoding="utf-8",
    )
    (edge / "broken.py").write_text("def broken(:\n    import still_seen\n", encoding="utf-8")

    expected = _native.python_scan_python_imports(tmp_path, ["ignored"])
    assert expected["edge/relative.py"] == ["..parent", ".sibling", "pkg.sub"]
    assert expected["edge/optional.py"] == ["optional_dep"]
    assert expected["edge/multiline.py"] == ["os", "pkg", "pkg.sub", "sys"]
    assert expected["edge/noise.py"] == ["real"]
    assert expected["edge/broken.py"] == ["still_seen"]
    if _native.NATIVE_AVAILABLE:
        assert _native.scan_python_imports(_native_root(tmp_path), ["ignored"]) == expected


def test_repo_scanner_output_is_identical_with_native_and_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _build_tree(tmp_path)
    native_graph = RepoScanner(tmp_path).scan()

    monkeypatch.setattr(_native, "NATIVE_AVAILABLE", False)
    fallback_graph = RepoScanner(tmp_path).scan()

    assert native_graph.modules == fallback_graph.modules
    assert native_graph.edges == fallback_graph.edges
    assert native_graph.entities == fallback_graph.entities
    assert native_graph.truncated == fallback_graph.truncated


def test_repo_scanner_rejects_symlinked_python_files_in_both_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "real.py").write_text("import os\n", encoding="utf-8")
    _symlink_or_skip(tmp_path / "real.py", tmp_path / "link.py")

    native_graph = RepoScanner(tmp_path).scan()
    monkeypatch.setattr(_native, "NATIVE_AVAILABLE", False)
    fallback_graph = RepoScanner(tmp_path).scan()

    assert "real.py" in native_graph.modules
    assert "link.py" not in native_graph.modules
    assert native_graph.modules == fallback_graph.modules
    assert native_graph.edges == fallback_graph.edges
    assert [path.name for path in RepoScanner(tmp_path).files()] == ["real.py"]


def test_walk_python_files_is_bounded_and_never_reads_contents(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _build_tree(tmp_path)
    ignored = ["ignored"]
    paths, truncated = _native.python_walk_python_files(tmp_path, ignored, 0)
    assert truncated is False
    assert paths == sorted(paths)
    assert "pkg/alpha.py" in paths
    assert not any(path.startswith("ignored/") for path in paths)

    limited, limited_truncated = _native.python_walk_python_files(tmp_path, ignored, 2)
    assert limited == paths[:2]
    assert limited_truncated is True
    exact, exact_truncated = _native.python_walk_python_files(tmp_path, ignored, len(paths))
    assert exact == paths
    assert exact_truncated is False
    assert _native.python_walk_python_files(tmp_path, ignored, -1) == (paths, False)

    if _native.NATIVE_AVAILABLE:
        for limit in (0, 2, len(paths), -1):
            expected = _native.python_walk_python_files(tmp_path, ignored, limit)
            assert _native.walk_python_files(_native_root(tmp_path), ignored, limit) == expected

    def forbidden_read(*args, **kwargs):
        raise AssertionError("path enumeration must not read file contents")

    monkeypatch.setattr(Path, "read_bytes", forbidden_read)
    assert _native.walk_python_files(tmp_path, ignored, 2) == (paths[:2], True)
    monkeypatch.setattr(_native, "NATIVE_AVAILABLE", False)
    assert _native.walk_python_files(tmp_path, ignored, 2) == (paths[:2], True)


def test_repo_scanner_parses_only_the_bounded_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for index in range(4):
        (tmp_path / f"module_{index}.py").write_text(f"import module_{(index + 1) % 4}\n", encoding="utf-8")
    parsed: list[str] = []
    original = RepoScanner._parse

    def tracking(self, path, module_id, dotted):
        parsed.append(module_id)
        return original(self, path, module_id, dotted)

    monkeypatch.setattr(RepoScanner, "_parse", tracking)
    graph = RepoScanner(tmp_path, max_files=2).scan()

    assert parsed == ["module_0.py", "module_1.py"]
    assert list(graph.modules) == parsed
    assert graph.truncated is True


def test_cold_sink_content_hash_does_not_apply_workspace_normalization() -> None:
    from early_agi.core.cold_sink import ColdSink, canonical_json

    payload = {"text": "line one\r\nline two"}
    with ColdSink() as sink:
        digest = sink.put("parity", payload)
    raw = canonical_json(payload)
    assert digest == hashlib.sha256(f"0\x1fparity\x1f{raw}".encode()).hexdigest()
    assert _native.sha256_hex(b"a\r\nb", canonicalize=False) == hashlib.sha256(b"a\r\nb").hexdigest()
    assert _native.sha256_hex(b"a\r\nb", canonicalize=True) == hashlib.sha256(b"a\nb").hexdigest()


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
    ignored = sorted(IGNORED_DIRS | {".venv-313", "native-dist", "target", "tmp-live"})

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
