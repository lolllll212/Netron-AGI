"""
Artifact value object - interactive deliverables produced by tool calls.

Artifacts are code blocks, test results, diagnostics, or any structured
output that benefits from a side-by-side preview in the chat UI. They are
immutable and flow through the ReAct loop as first-class results.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Artifact:
    """An interactive deliverable produced during a ReAct turn.

    Attributes:
        id: Stable content-addressed identifier (auto-generated if empty).
        kind: Artifact kind - "code", "test_result", "diagnostic", "text", "data".
        title: Human-readable title for the artifact panel.
        content: Full artifact content (code, output, etc.).
        preview: Short preview for the collapsed view (first ~200 chars).
        language: Syntax highlighting language (python, json, text, etc.).
        metadata: Extra key/value context (tool_id, file_path, etc.).
        created_at: Unix timestamp when the artifact was created.
    """

    id: str = field(default_factory=lambda: "")
    kind: str = ""
    title: str = ""
    content: str = ""
    preview: str = ""
    language: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        """Derive id from content if not provided, and trim preview."""
        if not self.id:
            object.__setattr__(
                self,
                "id",
                hashlib.sha256(self.content.encode("utf-8")).hexdigest()[:16],
            )
        if not self.preview:
            object.__setattr__(self, "preview", self.content[:200] + ("…" if len(self.content) > 200 else ""))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "content": self.content,
            "preview": self.preview,
            "language": self.language,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def code(
        cls,
        code: str,
        title: str = "Code",
        language: str = "python",
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        """Build a code artifact."""
        return cls(
            id="",
            kind="code",
            title=title,
            content=code,
            language=language,
            metadata=metadata or {},
        )

    @classmethod
    def text(
        cls,
        text: str,
        title: str = "Output",
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        """Build a plain-text artifact."""
        return cls(
            id="",
            kind="text",
            title=title,
            content=text,
            language="text",
            metadata=metadata or {},
        )

    @classmethod
    def diagnostic(
        cls,
        content: str,
        title: str = "Diagnostics",
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        """Build a diagnostic artifact."""
        return cls(
            id="",
            kind="diagnostic",
            title=title,
            content=content,
            language="text",
            metadata=metadata or {},
        )

    @classmethod
    def test_result(
        cls,
        content: str,
        title: str = "Test Results",
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        """Build a test result artifact."""
        return cls(
            id="",
            kind="test_result",
            title=title,
            content=content,
            language="text",
            metadata=metadata or {},
        )
