"""Bounded, allowlisted workspaces. Verification executes trusted local tests."""

from __future__ import annotations

import base64
import difflib
import json
import os
import sqlite3
import tempfile
import threading
from contextlib import closing, contextmanager, suppress
from pathlib import Path

from early_agi.core.cold_sink import ColdSink, SinkScope
from early_agi.operators.dark_state import ast_syntax_gate, pytest_gate

from .sandbox import excluded, repository_sandbox

EXCLUDED = frozenset({".git", ".netron", ".venv", "node_modules", "__pycache__", ".pytest_cache"})
_LOCKS = {}
_LOCAL = threading.local()
_LOCK = threading.Lock()


class PolicyCapExceeded(ValueError):
    """A bounded operation requires a changed local policy before proceeding."""


class Workspace:
    def __init__(self, root, *, sink_path=None, user_id=None, agent_id=None):
        supplied = Path(root).absolute()
        if supplied.is_symlink() or not supplied.is_dir():
            raise ValueError("workspace must be an existing non-symlink directory")
        self.root = supplied.resolve()
        if (self.root / ".netron").is_symlink():
            raise ValueError(".netron may not be a symlink")
        self.sink_path = (
            str(Path(sink_path).resolve()) if sink_path else str(self.root / ".netron/sink.sqlite3")
        )
        configured_sink = Path(self.sink_path)
        if configured_sink.is_relative_to(self.root) and not configured_sink.is_relative_to(
            self.root / ".netron"
        ):
            raise ValueError("an internal bridge sink must live under .netron")
        self.scope = SinkScope(user_id=user_id, agent_id=agent_id)
        with _LOCK:
            self.lock = _LOCKS.setdefault(str(self.root), threading.RLock())

    @contextmanager
    def transaction(self):
        """Serialize cooperating bridge processes; nested snapshots share a lease."""
        with self.lock:
            active = getattr(_LOCAL, "active", set())
            key = str(self.root)
            if key in active:
                yield
                return
            directory = self.root / ".netron"
            if directory.is_symlink():
                raise ValueError(".netron may not be a symlink")
            directory.mkdir(exist_ok=True)
            with closing(
                sqlite3.connect(directory / "workspace-lock.sqlite3", timeout=30, isolation_level=None)
            ) as db:
                db.execute("CREATE TABLE IF NOT EXISTS lease (id INTEGER PRIMARY KEY)")
                db.execute("BEGIN IMMEDIATE")
                _LOCAL.active = active | {key}
                try:
                    journal = directory / "pending.json"
                    if journal.exists():
                        pending = json.loads(journal.read_text())
                        with ColdSink(self.sink_path, scope=self.scope) as sink:
                            record = sink.get(pending["checkpoint"], verify=True)
                            if (
                                record is None
                                or record.kind != "workspace_snapshot"
                                or record.payload.get("root") != key
                                or record.payload.get("scope") != self.scope.as_dict()
                            ):
                                raise ValueError("pending recovery requires original workspace/scope/sink")
                            self._restore(record.payload["files"])
                            sink.put("workspace_recovery", pending, scope=self.scope)
                        journal.unlink()
                    yield
                    db.execute("COMMIT")
                finally:
                    _LOCAL.active = active
                    # Also release failed/canceled leases or a failed COMMIT.
                    # closing() then releases the Windows file handle immediately.
                    if db.in_transaction:
                        db.execute("ROLLBACK")

    def _journal(self, checkpoint):
        target = self.root / ".netron/pending.json"
        temporary = target.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump({"checkpoint": checkpoint}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)

    def _finish(self):
        (self.root / ".netron/pending.json").unlink(missing_ok=True)

    def path(self, relative):
        path = Path(relative)
        if not relative or path.is_absolute() or ".." in path.parts or any(p in EXCLUDED for p in path.parts):
            raise ValueError("path outside governed workspace")
        target = self.root / path
        for parent in [target, *target.parents]:
            if parent == self.root:
                break
            if parent.is_symlink():
                raise ValueError("symlinks are not governed files")
        if not target.resolve().is_relative_to(self.root):
            raise ValueError("path escaped workspace")
        return target

    def files(self):
        result = {}
        total = 0
        for directory, dirs, names in os.walk(self.root, followlinks=False):
            dirs[:] = sorted(
                d
                for d in dirs
                if not excluded((Path(directory) / d).relative_to(self.root))
                and not (Path(directory) / d).is_symlink()
            )
            for name in sorted(names):
                path = Path(directory) / name
                if excluded(path.relative_to(self.root)):
                    continue
                if path.is_symlink():
                    continue
                if not path.is_file():
                    raise ValueError("unsupported workspace entry")
                relative = path.relative_to(self.root).as_posix()
                if path.stat().st_size > 4_000_000:
                    raise PolicyCapExceeded("governed file exceeds 4 MB")
                data = path.read_bytes()
                total += len(data)
                if total > 32_000_000 or len(result) >= 2000:
                    raise PolicyCapExceeded("governed workspace exceeds 32 MB / 2000 files")
                result[relative] = {
                    "data": base64.b64encode(data).decode(),
                    "mode": path.stat().st_mode & 0o777,
                }
        return result

    def snapshot(self, label, *, run_id=None):
        with self.transaction(), ColdSink(self.sink_path, scope=self.scope) as sink:
            return sink.put(
                "workspace_snapshot",
                {
                    "root": str(self.root),
                    "label": label,
                    "files": self.files(),
                    "scope": self.scope.as_dict(),
                },
                scope=SinkScope(user_id=self.scope.user_id, agent_id=self.scope.agent_id, run_id=run_id),
            )

    def _restore(self, files):
        # Validate ALL paths and encodings before performing the first mutation.
        decoded = [
            (self.path(name), base64.b64decode(item["data"], validate=True), item["mode"])
            for name, item in files.items()
        ]
        current = self.files()
        for name in current.keys() - files.keys():
            self.path(name).unlink()
        # Empty directories carry no governed content; prune them so file/dir
        # topology changes can be restored without partial replacements.
        for directory, dirs, _names in os.walk(self.root, topdown=False, followlinks=False):
            for name in dirs:
                path = Path(directory) / name
                relative = path.relative_to(self.root)
                if not any(p in EXCLUDED for p in relative.parts) and not path.is_symlink():
                    with suppress(OSError):
                        path.rmdir()
        for path, data, mode in decoded:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            try:
                temporary.chmod(mode & 0o777)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def rollback(self, digest):
        with self.transaction(), ColdSink(self.sink_path, scope=self.scope) as sink:
            record = sink.get(digest, verify=True)
            if (
                record is None
                or record.kind != "workspace_snapshot"
                or record.payload.get("root") != str(self.root)
                or record.payload.get("scope") != self.scope.as_dict()
            ):
                raise ValueError("snapshot not found in workspace/scope")
            before = self.files()
            checkpoint = self.snapshot("before rollback")
            self._journal(checkpoint)
            try:
                self._restore(record.payload["files"])
                receipt = sink.put(
                    "workspace_rollback", {"state_hash": digest, "root": str(self.root)}, scope=self.scope
                )
                self._finish()
            except BaseException:
                self._restore(before)
                self._finish()
                raise
            return {"state_hash": digest, "receipt": receipt, "restored": True}

    def copy_to(self, target):
        for name, item in self.files().items():
            path = Path(target) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(item["data"]))
            path.chmod(item["mode"])

    @contextmanager
    def sandbox(self):
        # Exit the inner lifecycle before TemporaryDirectory removes its parent.
        with (
            tempfile.TemporaryDirectory(prefix="netron-repository-") as tmp,
            repository_sandbox(self.root, Path(tmp) / "repo") as (root, mode),
        ):
            yield root, mode

    def verify(self, gates=None, timeout_s=30):
        if not 0 < timeout_s <= 300:
            raise ValueError("timeout_s must be in (0,300]")
        names = ["syntax_valid", "tests_passing"] if gates is None else gates
        if not names or set(names) - {"syntax_valid", "tests_passing"}:
            raise ValueError("unknown or empty gate set")
        # Even test-generated files stay off the primary tree.
        with self.sandbox() as (tmp, _mode):
            sources = {str(p.relative_to(tmp)): p.read_text() for p in Path(tmp).rglob("*.py")}
            checks = {
                "syntax_valid": ast_syntax_gate("syntax_valid"),
                "tests_passing": pytest_gate("tests_passing", timeout=timeout_s),
            }
            results = [checks[n].evaluate({"repo_root": tmp, "sources": sources}) for n in names]
        return {
            "passed": all(r.passed is True for r in results),
            "gates": {r.name: r.verdict for r in results},
            "constraints": [
                (r.constraint or f"assert {r.name}")[:500] for r in results if r.passed is not True
            ],
        }

    def apply_patch(self, edits, *, allow_writes=False):
        if not allow_writes:
            return {"status": "input-required", "constraints": ["explicit local write approval required"]}
        if not isinstance(edits, dict) or not edits or len(edits) > 100:
            raise ValueError("patch must contain 1..100 path/content entries")
        with self.transaction():
            before = self.files()
            for name, content in edits.items():
                self.path(name)
                path = Path(name)
                if (
                    "tests" in path.parts
                    or path.name.startswith("test_")
                    or path.name.endswith("_test.py")
                    or path.name in {"conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"}
                ):
                    raise ValueError("patch may not modify the verification contract")
                if content is not None and (
                    not isinstance(content, str) or len(content.encode()) > 4_000_000
                ):
                    raise PolicyCapExceeded("patch content exceeds policy")
            with tempfile.TemporaryDirectory(prefix="netron-patch-") as tmp:
                self.copy_to(tmp)
                staged = Workspace(tmp)
                diffs = []
                for name, content in edits.items():
                    path = staged.path(name)
                    previous = path.read_text() if path.exists() else ""
                    if content is None:
                        path.unlink(missing_ok=True)
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(content)
                    diffs.extend(
                        difflib.unified_diff(
                            previous.splitlines(True),
                            (content or "").splitlines(True),
                            fromfile=name,
                            tofile=name,
                        )
                    )
                verification = staged.verify()
                if not verification["passed"]:
                    return {"status": "failed", **verification, "rolled_back": True}
                if self.files() != before:
                    raise ValueError("workspace changed during verification")
                checkpoint = self.snapshot("before verified patch")
                self._journal(checkpoint)
                try:
                    self._restore(staged.files())
                    with ColdSink(self.sink_path, scope=self.scope) as sink:
                        receipt = sink.put(
                            "verified_patch",
                            {
                                "checkpoint": checkpoint,
                                "diff": "".join(diffs),
                                "gates": verification["gates"],
                                "completed": True,
                            },
                            scope=self.scope,
                        )
                    self._finish()
                except BaseException:
                    self._restore(before)
                    self._finish()
                    raise
                return {
                    "status": "completed",
                    "diff": "".join(diffs),
                    "receipt": receipt,
                    "checkpoint": checkpoint,
                    **verification,
                }
