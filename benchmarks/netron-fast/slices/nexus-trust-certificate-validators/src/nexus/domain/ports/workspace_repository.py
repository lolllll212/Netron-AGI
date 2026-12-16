"""
Port for CurrentWorkspace persistence.

Implementations can use Redis, JSON file, or any key-value store.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from nexus.domain.entities.workspace import CurrentWorkspace, WorkspaceCandidate


class WorkspaceRepository(ABC):
    """Persistence port for the active workspace per tenant."""

    @abstractmethod
    async def get(self, tenant_id: str) -> CurrentWorkspace | None:
        """Get the current workspace for a tenant."""
        ...

    @abstractmethod
    async def set(self, workspace: CurrentWorkspace) -> None:
        """Set the current workspace for a tenant."""
        ...

    @abstractmethod
    async def clear(self, tenant_id: str) -> None:
        """Clear the current workspace for a tenant."""
        ...

    @abstractmethod
    async def list_candidates(self, tenant_id: str, root: str) -> list[WorkspaceCandidate]:
        """Discover candidate workspaces under a root path."""
        ...


class WorkspaceRepositoryFactory(ABC):
    """Factory for creating WorkspaceRepository instances."""

    @abstractmethod
    def create(self) -> WorkspaceRepository: ...
