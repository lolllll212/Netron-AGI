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
