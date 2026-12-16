"""Port for versioned system prompts.

Prompts are global (not tenant-scoped): they describe how the agent reasons,
not what data it may see. Every write creates a new immutable version; only one
version per name is active at a time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from nexus.domain.value_objects.system_prompt import SystemPrompt


class PromptStore(ABC):
    """Stores named, monotonically versioned system prompts."""

    @abstractmethod
    async def create(
        self,
        name: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
        activate: bool = False,
    ) -> SystemPrompt:
        """Create the next version of ``name`` (optionally activating it)."""

    @abstractmethod
    async def get_active(self, name: str) -> SystemPrompt | None:
        """Return the active version of ``name``, or ``None`` if unknown."""

    @abstractmethod
    async def get(self, name: str, version: int) -> SystemPrompt | None:
        """Return one specific version, or ``None`` if it does not exist."""

    @abstractmethod
    async def list_active(self) -> list[SystemPrompt]:
        """Return the active version of every known prompt name."""

    @abstractmethod
    async def list_versions(self, name: str) -> list[SystemPrompt]:
        """Return every version of ``name`` in ascending version order."""

    @abstractmethod
    async def activate(self, name: str, version: int) -> SystemPrompt | None:
        """Activate one version; ``None`` when the name/version is unknown."""
