"""Dependency-free transaction and local policy regressions."""

import json
from unittest.mock import patch

import pytest

from early_agi.bridge.workspace import Workspace
from early_agi.core.cold_sink import ColdSink


def test_journal_recovery_and_file_directory_topology(tmp_path):
    (tmp_path / "a").write_bytes(b"original\x00bytes")
    workspace = Workspace(tmp_path)
    checkpoint = workspace.snapshot("before")
    workspace._journal(checkpoint)
    (tmp_path / "a").unlink()
    (tmp_path / "a").mkdir()
    (tmp_path / "a/new").write_text("incomplete mutation")
    # Simulate a subsequent process opening the workspace after a crash.
    recovered = Workspace(tmp_path)
    recovered.snapshot("after recovery")
    assert (tmp_path / "a").read_bytes() == b"original\x00bytes"
    assert not (tmp_path / ".netron/pending.json").exists()
    with ColdSink(workspace.sink_path) as sink:
        assert len(sink.records(kinds=("workspace_recovery",))) == 1


def test_failed_restore_recovers_exact_content(tmp_path):
    (tmp_path / "a").write_text("before")
    workspace = Workspace(tmp_path)
    digest = workspace.snapshot("original")
    (tmp_path / "a").write_text("current")
    real = workspace._restore
    calls = []

    def fail_once(files):
        calls.append(True)
        if len(calls) == 1:
            (tmp_path / "a").write_text("partial")
            raise OSError("disk failure")
        return real(files)

    with patch.object(workspace, "_restore", side_effect=fail_once), pytest.raises(OSError):
        workspace.rollback(digest)
    assert (tmp_path / "a").read_text() == "current"
    assert not (tmp_path / ".netron/pending.json").exists()


def test_verifier_contract_is_immutable_and_snapshot_scope_checked(tmp_path):
    (tmp_path / "test_fixed.py").write_text("assert False")
    workspace = Workspace(tmp_path, user_id="alice")
    with pytest.raises(ValueError, match="verification contract"):
        workspace.apply_patch({"test_fixed.py": "assert True"}, allow_writes=True)
    for path in ("../escape", "/escape", ".git/config", ".netron/pending.json"):
        with pytest.raises(ValueError):
            workspace.path(path)
    digest = workspace.snapshot("alice")
    with pytest.raises(ValueError, match="scope"):
        Workspace(tmp_path, user_id="bob").rollback(digest)
    assert json.loads(json.dumps(workspace.files()))


def test_optional_clis_fail_with_install_hints_without_importing_sdk(tmp_path, monkeypatch, capsys):
    import builtins

    from early_agi.a2a.cli import main as a2a_main
    from early_agi.mcp.cli import main as mcp_main

    original = builtins.__import__

    def without_sdks(name, *args, **kwargs):
        if name == "mcp" or name.startswith("mcp.") or name == "a2a" or name.startswith("a2a."):
            raise ImportError("SDK intentionally absent")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sdks)
    for cli, extra in ((mcp_main, "mcp"), (a2a_main, "a2a")):
        with pytest.raises(SystemExit) as exc:
            cli(["--repo", str(tmp_path)])
        assert exc.value.code == 2
        assert f"early-agi[{extra}]" in capsys.readouterr().err


def test_cli_preserves_demo_dispatch(monkeypatch):
    from early_agi import cli, demo

    calls = []
    monkeypatch.setattr(demo, "main", lambda args: calls.append(args) or 0)
    assert cli.main(["--no-dotenv"]) == 0
    assert calls == [["--no-dotenv"]]


@pytest.mark.parametrize("fail", [False, True])
def test_workspace_lease_connection_closes_on_every_exit(tmp_path, monkeypatch, fail):
    import sqlite3

    import early_agi.bridge.workspace as module

    real_connect = sqlite3.connect
    connections = []

    def connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(module.sqlite3, "connect", connect)
    workspace = Workspace(tmp_path)
    try:
        with workspace.transaction(), workspace.transaction():
            assert len(connections) == 1  # nested calls share the same lease
            if fail:
                raise RuntimeError("simulated failure")
    except RuntimeError:
        assert fail
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].execute("SELECT 1")
    # No garbage collection is needed before acquiring a fresh lease.
    with workspace.transaction():
        assert connections[-1].in_transaction


@pytest.mark.parametrize("fail", [False, True])
def test_workspace_temporary_directory_cleanup_releases_windows_handle(fail):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="netron-lock-cleanup-") as directory:
        root = Path(directory).resolve()
        workspace = Workspace(root)
        try:
            with workspace.transaction():
                assert (root / ".netron/workspace-lock.sqlite3").is_file()
                if fail:
                    raise RuntimeError("simulated cancellation")
        except RuntimeError:
            assert fail
    # Keep Workspace alive through cleanup: success cannot depend on GC.
    assert workspace.root == root
    assert not root.exists()  # Windows raises PermissionError here on a leaked handle.


@pytest.mark.parametrize("dirty", [False, True])
def test_repository_sandbox_write_isolation_and_git_teardown(tmp_path, dirty):
    import subprocess

    from early_agi.bridge.workspace import Workspace

    root = tmp_path / "source"
    root.mkdir()
    (root / "module.py").write_text("VALUE = 1\n")

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
        ).stdout

    git("init")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "base")
    if dirty:
        (root / "untracked_source.py").write_text("VALUE = 2\n")
    with Workspace(root).sandbox() as (sandbox, mode):
        assert mode == ("temp_copy" if dirty else "git_worktree")
        (sandbox / "module.py").write_text("VALUE = 9\n")
        assert (root / "module.py").read_text() == "VALUE = 1\n"
        if dirty:
            assert (sandbox / "untracked_source.py").read_text() == "VALUE = 2\n"
    assert not sandbox.exists()
    assert git("worktree", "list", "--porcelain").count("worktree ") == 1


def test_copy_preserves_ignored_source_excludes_only_build_paths(tmp_path):
    from early_agi.bridge.workspace import Workspace

    root = tmp_path / "source"
    root.mkdir()
    (root / ".gitignore").write_text("ignored_source.py\n")
    (root / "ignored_source.py").write_text("VALUE = 1\n")
    for directory in (".venv-313", "node_modules", "native/netron_native/target"):
        path = root / directory
        path.mkdir(parents=True)
        (path / "artifact.py").write_text("junk")
    (root / "target").mkdir()
    (root / "target" / "source.py").write_text("keep")
    with Workspace(root).sandbox() as (sandbox, mode):
        assert mode == "temp_copy"
        assert (sandbox / "ignored_source.py").exists()
        assert (sandbox / "target/source.py").exists()
        assert not (sandbox / ".venv-313").exists()
        assert not (sandbox / "native/netron_native/target").exists()
