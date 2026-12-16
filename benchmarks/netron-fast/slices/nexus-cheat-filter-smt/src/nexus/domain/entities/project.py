"""Project entity - persistent workspace with file context across sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from uuid import uuid4

from nexus.domain.value_objects.clock import utc_now


@dataclass
class Project:
    """A persistent project workspace with indexed files and conversation context.

    Projects let users upload files once and reference them across chat sessions,
    so they never have to re-explain context. The file_index maps relative paths
    to content summaries or full text for ReAct context injection.
    """

    project_id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    tenant_id: str = "default"
    file_index: dict[str, str] = field(default_factory=dict)  # path -> content summary
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    metadata: dict[str, str] = field(default_factory=dict)

    def add_file(self, path: str, content: str) -> None:
        """Add or update a file in the project index."""
        self.file_index[path] = content
        self.updated_at = utc_now()

    def remove_file(self, path: str) -> bool:
        """Remove a file from the project index. Returns True if removed."""
        if path in self.file_index:
            del self.file_index[path]
            self.updated_at = utc_now()
            return True
        return False

    def get_file(self, path: str) -> str | None:
        """Get a file's content from the project index."""
        return self.file_index.get(path)

    def as_dict(self) -> dict:
        return {
            "project_id": self.project_id,
            "name": self.name,
            "tenant_id": self.tenant_id,
            "file_index": dict(self.file_index),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "metadata": dict(self.metadata),
        }
