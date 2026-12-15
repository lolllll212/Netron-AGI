"""Isolated git-worktree/temp-copy lifecycle shared by race workers."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from .models import BranchSpec

_IGNORED_COPY_PARTS = shutil.ignore_patterns(
    ".git", ".pytest_cache", "__pycache__", ".venv", "venv", "node_modules"
)


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-")
    return cleaned or "branch"


def _git_output(root: Path, *args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _clean_git_source(root: Path) -> bool:
    try:
        inside = _git_output(root, "rev-parse", "--is-inside-work-tree")
        top = _git_output(root, "rev-parse", "--show-toplevel")
        status = _git_output(root, "status", "--porcelain", "--untracked-files=all")
    except (OSError, subprocess.SubprocessError):
        return False
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return False
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
        return False
    return not status.stdout.strip()


def sandbox_destination(parent: str | Path, run_id: str, branch_id: str) -> Path:
    """Deterministic child sandbox path for one branch of a race."""

    return Path(parent) / f"{_safe_name(run_id)}-{_safe_name(branch_id)}"


def _materialise_sandbox(spec: BranchSpec) -> tuple[Path, str]:
    parent = Path(spec.sandbox_parent)
    parent.mkdir(parents=True, exist_ok=True)
    dest = sandbox_destination(parent, spec.run_id, spec.branch_id)
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    source = Path(spec.source_root)
    from ...bridge.sandbox import create

    return dest, create(source, dest)


def _cleanup_sandbox(spec: BranchSpec, dest: Path, mode: str) -> None:
    from ...bridge.sandbox import cleanup

    cleanup(Path(spec.source_root), dest, mode)
