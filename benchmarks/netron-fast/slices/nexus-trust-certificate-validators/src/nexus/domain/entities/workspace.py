"""
CurrentWorkspace entity - tracks the active workspace/project for a tenant.

This enables multi-turn coding sessions where the agent remembers
which project it's working on without explicit path references.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class CurrentWorkspace:
    """The currently active workspace for a tenant."""

    tenant_id: str
    path: str  # Absolute path to workspace root
    name: str  # Human-readable name (e.g., "nexus-training-coding-result")
    updated_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def path_obj(self) -> Path:
        return Path(self.path)

    @property
    def exists(self) -> bool:
        return self.path_obj.exists()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "path": self.path,
            "name": self.name,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CurrentWorkspace:
        return cls(
            tenant_id=data["tenant_id"],
            path=data["path"],
            name=data["name"],
            updated_at=data.get("updated_at", time.time()),
            metadata=data.get("metadata", {}),
        )

    def update_timestamp(self) -> None:
        self.updated_at = time.time()

    def set_meta(self, key: str, value: Any) -> None:
        self.metadata[key] = value
        self.update_timestamp()

    def get_meta(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)


@dataclass(slots=True)
class WorkspaceCandidate:
    """A candidate workspace discovered in the filesystem."""

    path: str
    name: str
    is_git_repo: bool = False
    has_pyproject: bool = False
    last_modified: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "name": self.name,
            "is_git_repo": self.is_git_repo,
            "has_pyproject": self.has_pyproject,
            "last_modified": self.last_modified,
        }
