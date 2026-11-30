"""Deterministic, real multi-file Python repair fixtures.

Each fixture writes a tiny repository with pytest files, then exposes two or more
full-file candidate patches. The first candidate is deliberately incomplete; the
golden candidate fixes both sides of a cross-module bug. Needle-moving test files
and conftest are never in the editable allowlist.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import Any

from ..contracts import FileEdit, is_safe_relative, validated_edits


def _py(text: str) -> str:
    return dedent(text).lstrip()


def _fixture_files(
    *, package: str, sources: dict[str, str], test_name: str, test_source: str
) -> tuple[tuple[str, str], ...]:
    conftest = _py(
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        ROOT = Path(__file__).resolve().parent
        sys.path.insert(0, str(ROOT))
        """
    )
    files: list[tuple[str, str]] = [
        ("conftest.py", conftest),
        (f"{package}/__init__.py", f"# {package} package\n"),
    ]
    files.extend((path, _py(source)) for path, source in sources.items())
    files.append((f"tests/{test_name}", _py(test_source)))
    return tuple(files)


@dataclass(frozen=True, slots=True)
class PatchCandidate:
    name: str
    edits: tuple[FileEdit, ...]
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "edits": [edit.as_dict() for edit in self.edits],
            "rationale": self.rationale,
        }


@dataclass(frozen=True, slots=True)
class BugFixture:
    id: str
    task: str
    files: tuple[tuple[str, str], ...]
    candidates: tuple[PatchCandidate, ...]
    probe_hint: str
    fix_index: int = 1

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError(f"fixture {self.id!r} needs at least one candidate")
        if not 0 <= self.fix_index < len(self.candidates):
            raise ValueError(f"fixture {self.id!r} has an invalid fix_index")
        allowed = self.editable_paths
        for path, _ in self.files:
            if not is_safe_relative(path):
                raise ValueError(f"fixture {self.id!r} contains unsafe path {path!r}")
        for candidate in self.candidates:
            validated_edits(candidate.edits, allowed)

    @property
    def file_map(self) -> dict[str, str]:
        return dict(self.files)

    @property
    def editable_paths(self) -> tuple[str, ...]:
        return tuple(
            path for path, _ in self.files if path != "conftest.py" and not path.startswith("tests/")
        )

    @property
    def test_targets(self) -> tuple[str, ...]:
        return tuple(
            path
            for path, _ in self.files
            if path.startswith("tests/") and path.endswith(".py") and Path(path).name.startswith("test_")
        )

    @property
    def fix_candidate(self) -> PatchCandidate:
        return self.candidates[self.fix_index]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "files": [path for path, _ in self.files],
            "editable_paths": list(self.editable_paths),
            "test_targets": list(self.test_targets),
            "fix_candidate": self.fix_candidate.name,
            "probe_hint": self.probe_hint,
        }
