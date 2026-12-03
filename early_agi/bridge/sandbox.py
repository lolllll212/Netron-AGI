"""Copy-isolated repository sandboxes; never writable hardlinks."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from contextlib import contextmanager
from pathlib import Path


def excluded(relative):
    parts = Path(relative).parts
    return any(
        p in {".git", ".netron", "__pycache__", "node_modules", ".pytest_cache"} or p.startswith(".venv")
        for p in parts
    ) or tuple(parts[:3]) == ("native", "netron_native", "target")


def _link(path):
    metadata = path.lstat()
    return path.is_symlink() or bool(
        getattr(metadata, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)


def create(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or destination.is_relative_to(source):
        raise ValueError("sandbox must be outside source")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("sandbox destination must be empty")
    # Reject symlinks rather than following them into potentially external trees.
    for directory, dirs, names in os.walk(source, followlinks=False):
        dirs[:] = [d for d in dirs if not excluded((Path(directory) / d).relative_to(source))]
        if any(
            _link(Path(directory) / n)
            for n in [*dirs, *names]
            if not excluded((Path(directory) / n).relative_to(source))
        ):
            raise ValueError("symlink in governed source")
    clean = False
    try:
        top = git(source, "rev-parse", "--show-toplevel")
        status = git(source, "status", "--porcelain", "--untracked-files=all")
        ignored = git(source, "ls-files", "--others", "--ignored", "--exclude-standard")
        # Ignored source is still source: worktree checkout would silently lose it.
        clean = (
            top.returncode == status.returncode == ignored.returncode == 0
            and Path(top.stdout.strip()).resolve() == source
            and not status.stdout.strip()
            and all(excluded(p) for p in ignored.stdout.splitlines())
        )
        if clean:
            result = git(source, "worktree", "add", "--detach", str(destination), "HEAD")
            if result.returncode == 0:
                return "git_worktree"
    except (OSError, subprocess.SubprocessError):
        pass
    if destination.exists():
        shutil.rmtree(destination)

    def ignore(directory, names):
        return [name for name in names if excluded((Path(directory) / name).relative_to(source))]

    shutil.copytree(source, destination, ignore=ignore)
    return "temp_copy"


def cleanup(source, destination, mode):
    destination = Path(destination)
    if mode == "git_worktree":
        result = git(source, "worktree", "remove", "--force", str(destination))
        if result.returncode != 0:
            if destination.exists():
                shutil.rmtree(destination)
            result = git(source, "worktree", "prune", "--expire", "now")
            if result.returncode != 0:
                raise OSError(result.stderr)
    if destination.exists():
        shutil.rmtree(destination)


@contextmanager
def repository_sandbox(source, destination):
    mode = create(source, destination)
    try:
        yield Path(destination), mode
    finally:
        cleanup(source, destination, mode)
