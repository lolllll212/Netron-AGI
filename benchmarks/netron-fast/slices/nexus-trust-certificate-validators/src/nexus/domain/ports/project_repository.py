"""Port for project repository - persistent project workspaces."""

from __future__ import annotations

from abc import ABC, abstractmethod

from nexus.domain.entities.project import Project


class ProjectRepository(ABC):
    """Stores and retrieves persistent project workspaces.

    Projects are tenant-scoped: a user can only see their own projects within
    their tenant. Every project has a file_index mapping paths to content for
    ReAct context injection.
    """

    @abstractmethod
    async def create(self, project: Project) -> Project:
        """Create a new project. Returns the project with its assigned ID."""

    @abstractmethod
    async def get(self, project_id: str, tenant_id: str) -> Project | None:
        """Return a project by ID, or None if not found or not owned by tenant."""

    @abstractmethod
    async def list(self, tenant_id: str) -> list[Project]:
        """Return all projects for a tenant, most recently updated first."""

    @abstractmethod
    async def update(self, project: Project) -> Project | None:
        """Update an existing project. Returns None if not found."""

    @abstractmethod
    async def delete(self, project_id: str, tenant_id: str) -> bool:
        """Delete a project. Returns True if deleted."""

    @abstractmethod
    async def add_file(self, project_id: str, tenant_id: str, path: str, content: str) -> Project | None:
        """Add or update a file in a project's index."""

    @abstractmethod
    async def remove_file(self, project_id: str, tenant_id: str, path: str) -> Project | None:
        """Remove a file from a project's index."""
