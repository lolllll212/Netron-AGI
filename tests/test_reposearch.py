"""Persistent fallback search correctness; native parity is separately conditional."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from early_agi import _native
from early_agi.search import index_repo, search_code, search_imports


@pytest.fixture
def source(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/__init__.py").write_text("")
    (tmp_path / "pkg/utils.py").write_text("def stableSymbol():\n    return 1\n")
    (tmp_path / "pkg/main.py").write_text(
        "from .utils import stableSymbol\nimport ast\ndef calculate_total():\n    ast.parse('x')\n    stableSymbol()\n    return 3\n"
    )
    return tmp_path


def test_incremental_preserves_unchanged_edits_deletes(source):
    first = index_repo(source)
    assert first == {"files_indexed": 3, "files_skipped": 0, "files_deleted": 0, "files_total": 3}
    second = index_repo(source, incremental=True)
    assert second["files_indexed"] == 0 and second["files_skipped"] == 3
    assert search_code("stableSymbol", source)
    main = source / "pkg/main.py"
    main.write_text(main.read_text().replace("calculate_total", "updated_total"))
    changed = index_repo(source, incremental=True)
    assert changed["files_indexed"] == 1 and changed["files_skipped"] == 2
    assert search_code("updated_total", source)[0]["line_number"] == 3
    assert search_code("stableSymbol", source)
    (source / "pkg/utils.py").unlink()
    deleted = index_repo(source, incremental=True)
    assert deleted["files_deleted"] == 1
    assert all(h["file_path"] != "pkg/utils.py" for h in search_code("stableSymbol", source))
    assert (source / ".netron/index/ast_cache.json").exists()
    assert (source / ".netron/index/import_graph.json").exists()
    assert not (source / ".netron_index").exists()


@pytest.mark.parametrize(
    "query", ["ast.parse", "foo(bar)", "x[0]", "(", '" OR * - : +', "", "calculateTotal"]
)
def test_punctuation_queries_never_raise(source, query):
    index_repo(source)
    result = search_code(query, source)
    for hit in result:
        assert set(hit) == {"file_path", "line_number", "snippet", "score"}
        assert not Path(hit["file_path"]).is_absolute() and "\\" not in hit["file_path"]
        assert len(hit["snippet"].splitlines()) == 3


def test_ast_conjunction_relative_imports_and_identifiers(source):
    index_repo(source)
    hits = search_code("func_call(ast.parse) AND func_call(stableSymbol)", source, "ast")
    assert [(h["file_path"], h["line_number"]) for h in hits] == [("pkg/main.py", 4), ("pkg/main.py", 5)]
    assert search_code("func_call(absent) AND func_call(ast.parse)", source, "ast") == []
    assert search_code("invalid AST query", source, "ast") == []
    assert search_imports("pkg.utils", source)[0]["file_path"] == "pkg/main.py"
    assert search_imports("pkg.utils.stableSymbol", source)[0]["line_number"] == 1
    assert search_code("calculate_total", source)[0]["line_number"] == 3
    assert search_code("calculate", source)[0]["line_number"] == 3


def test_exclusions_and_clean_git_status(source):
    for name in (".git", ".netron", ".venv-313", "__pycache__", "node_modules", "target", "nested/target"):
        directory = source / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "secret.py").write_text("phantomquux = 1\n")
    # Fake .git isn't a real repository yet.
    (source / ".git/secret.py").unlink()
    (source / ".git").rmdir()
    (source / ".gitignore").write_text(".netron/\n")

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(source), *args], check=True, text=True, capture_output=True
        ).stdout

    git("init")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "initial")
    index_repo(source)
    assert not search_code("phantomquux", source)
    assert not git("status", "--porcelain")


def test_nanosecond_metadata_and_cleanup():
    with TemporaryDirectory(prefix="netron-search-") as tmp:
        root = Path(tmp)
        path = root / "test.py"
        path.write_text("oldquux = 1\n")
        index_repo(root)
        initial = path.stat().st_mtime_ns
        path.write_text("newquux = 1\n")
        os.utime(path, ns=(initial + 1_000_000, initial + 1_000_000))
        assert index_repo(root, True)["files_indexed"] == 1
        assert search_code("newquux", root)
        assert not search_code("oldquux", root)
    assert not root.exists()  # Also run on Windows: no reader/writer handles held.


def test_explicit_python_fallback_parity(source, monkeypatch):
    _native.python_index_repo(source)
    expected = {
        (mode, query): _native.python_search_code(query, source, mode)
        for mode, query in (
            ("fts", "stableSymbol"),
            ("ast", "func_call(ast.parse)"),
            ("imports", "pkg.utils"),
        )
    }
    monkeypatch.setattr(_native, "_native_impl", None)
    index_repo(source)
    for (mode, query), hits in expected.items():
        assert search_code(query, source, mode) == hits


def test_opt_in_scanner_and_localizer(source, monkeypatch):
    from early_agi.core.coupling import RepoScanner
    from early_agi.solve.localizer import localize

    monkeypatch.setenv("NETRON_REPOSEARCH", "1")
    graph = RepoScanner(source).scan()
    assert "pkg/main.py" in graph.modules
    assert "pkg/main.py" in localize(source, "calculate total")["editable_paths"]
    assert (source / ".netron/index/index.json").exists()


def test_index_symlink_rejected(source, tmp_path):
    # link target outside root must never be traversed for reads or persistence.
    target = tmp_path.parent / (tmp_path.name + "-outside")
    target.mkdir()
    (target / "external.py").write_text("externalSecret = 1\n")
    try:
        (source / "linked").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks require privileges")
    index_repo(source)
    assert not search_code("externalSecret", source)


def test_relative_parent_import_and_rebuild_after_corrupt_manifest(source):
    (source / "pkg/sub").mkdir()
    (source / "pkg/sub/__init__.py").write_text("from ..utils import stableSymbol\n")
    index_repo(source)
    assert any(h["file_path"] == "pkg/sub/__init__.py" for h in search_imports("pkg.utils", source))
    (source / ".netron/index/index.json").write_text("{interrupted")
    assert index_repo(source, True)["files_indexed"] == 4
    assert search_code("stableSymbol", source)


def test_index_storage_rejects_redirected_state(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "repo"
    root.mkdir()
    try:
        (root / ".netron").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks require privileges")
    with pytest.raises(ValueError, match="ordinary directory"):
        index_repo(root)
    assert not list(outside.iterdir())
