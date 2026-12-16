"""
Authentication and Authorization Ports.

Defines the interfaces for auth operations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from nexus.domain.auth import (
    APIKey,
    AuditLog,
    Organization,
    OrganizationMember,
    Project,
    ProjectMember,
    Role,
    Session,
    User,
)


@dataclass(frozen=True, slots=True)
class AuthResult:
    """Result of authentication attempt."""

    success: bool
    user: User | None = None
    session: Session | None = None
    access_token: str | None = None
    refresh_token: str | None = None
    expires_at: datetime | None = None
    error: str | None = None
    requires_mfa: bool = False
    mfa_methods: list[str] = ()


@dataclass(frozen=True, slots=True)
class TokenPayload:
    """JWT token payload."""

    sub: str  # user_id
    org_id: str | None = None
    roles: dict[str, str] = None  # org_id -> role
    permissions: list[str] = None
    session_id: str = ""
    exp: int = 0
    iat: int = 0
    type: str = "access"  # access, refresh


class UserRepository(ABC):
    """User data access."""

    @abstractmethod
    async def create(self, user: User) -> User:
        ...

    @abstractmethod
    async def get_by_id(self, user_id: str) -> User | None:
        ...

    @abstractmethod
    async def get_by_email(self, email: str) -> User | None:
        ...

    @abstractmethod
    async def get_by_username(self, username: str) -> User | None:
        ...

    @abstractmethod
    async def update(self, user: User) -> User:
        ...

    @abstractmethod
    async def delete(self, user_id: str) -> bool:
        ...

    @abstractmethod
    async def list(self, offset: int = 0, limit: int = 50, filters: dict | None = None) -> list[User]:
        ...


class OrganizationRepository(ABC):
    """Organization data access."""

    @abstractmethod
    async def create(self, org: Organization) -> Organization:
        ...

    @abstractmethod
    async def get_by_id(self, org_id: str) -> Organization | None:
        ...

    @abstractmethod
    async def get_by_slug(self, slug: str) -> Organization | None:
        ...

    @abstractmethod
    async def update(self, org: Organization) -> Organization:
        ...

    @abstractmethod
    async def delete(self, org_id: str) -> bool:
        ...

    @abstractmethod
    async def list(self, offset: int = 0, limit: int = 50, filters: dict | None = None) -> list[Organization]:
        ...


class OrganizationMemberRepository(ABC):
    """Organization membership data access."""

    @abstractmethod
    async def create(self, member: OrganizationMember) -> OrganizationMember:
        ...

    @abstractmethod
    async def get_by_id(self, member_id: str) -> OrganizationMember | None:
        ...

    @abstractmethod
    async def get_by_org_and_user(self, org_id: str, user_id: str) -> OrganizationMember | None:
        ...

    @abstractmethod
    async def get_members(self, org_id: str) -> list[OrganizationMember]:
        ...

    @abstractmethod
    async def get_user_organizations(self, user_id: str) -> list[OrganizationMember]:
        ...

    @abstractmethod
    async def update(self, member: OrganizationMember) -> OrganizationMember:
        ...

    @abstractmethod
    async def delete(self, member_id: str) -> bool:
        ...


class ProjectRepository(ABC):
    """Project data access."""

    @abstractmethod
    async def create(self, project: Project) -> Project:
        ...

    @abstractmethod
    async def get_by_id(self, project_id: str) -> Project | None:
        ...

    @abstractmethod
    async def get_by_org(self, org_id: str, include_archived: bool = False) -> list[Project]:
        ...

    @abstractmethod
    async def update(self, project: Project) -> Project:
        ...

    @abstractmethod
    async def delete(self, project_id: str) -> bool:
        ...

    @abstractmethod
    async def list(self, offset: int = 0, limit: int = 50, filters: dict | None = None) -> list[Project]:
        ...


class ProjectMemberRepository(ABC):
    """Project membership data access."""

    @abstractmethod
    async def create(self, member: ProjectMember) -> ProjectMember:
        ...

    @abstractmethod
    async def get_by_id(self, member_id: str) -> ProjectMember | None:
        ...

    @abstractmethod
    async def get_members(self, project_id: str) -> list[ProjectMember]:
        ...

    @abstractmethod
    async def get_user_projects(self, user_id: str) -> list[ProjectMember]:
        ...

    @abstractmethod
    async def update(self, member: ProjectMember) -> ProjectMember:
        ...

    @abstractmethod
    async def delete(self, member_id: str) -> bool:
        ...


class APIKeyRepository(ABC):
    """API key data access."""

    @abstractmethod
    async def create(self, key: APIKey) -> APIKey:
        ...

    @abstractmethod
    async def get_by_id(self, key_id: str) -> APIKey | None:
        ...

    @abstractmethod
    async def get_by_hash(self, key_hash: str) -> APIKey | None:
        ...

    @abstractmethod
    async def get_by_org(self, org_id: str) -> list[APIKey]:
        ...

    @abstractmethod
    async def get_by_user(self, user_id: str) -> list[APIKey]:
        ...

    @abstractmethod
    async def update(self, key: APIKey) -> APIKey:
        ...

    @abstractmethod
    async def revoke(self, key_id: str) -> bool:
        ...


class SessionRepository(ABC):
    """Session data access."""

    @abstractmethod
    async def create(self, session: Session) -> Session:
        ...

    @abstractmethod
    async def get_by_id(self, session_id: str) -> Session | None:
        ...

    @abstractmethod
    async def get_by_access_token(self, token: str) -> Session | None:
        ...

    @abstractmethod
    async def get_by_refresh_token(self, token: str) -> Session | None:
        ...

    @abstractmethod
    async def get_user_sessions(self, user_id: str) -> list[Session]:
        ...

    @abstractmethod
    async def update(self, session: Session) -> Session:
        ...

    @abstractmethod
    async def revoke(self, session_id: str) -> bool:
        ...

    @abstractmethod
    async def revoke_user_sessions(self, user_id: str, except_session: str | None = None) -> int:
        ...

    @abstractmethod
    async def cleanup_expired(self) -> int:
        ...


class AuditLogRepository(ABC):
    """Audit log data access."""

    @abstractmethod
    async def create(self, log: AuditLog) -> AuditLog:
        ...

    @abstractmethod
    async def query(
        self,
        organization_id: str | None = None,
        user_id: str | None = None,
        action: str | None = None,
        resource_type: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[AuditLog]:
        ...


class AuthProvider(ABC):
    """Authentication provider interface."""

    @abstractmethod
    async def authenticate(self, email: str, password: str) -> AuthResult:
        ...

    @abstractmethod
    async def register(self, email: str, username: str, password: str, full_name: str | None = None) -> AuthResult:
        ...

    @abstractmethod
    async def refresh_token(self, refresh_token: str) -> AuthResult:
        ...

    @abstractmethod
    async def revoke_token(self, access_token: str) -> bool:
        ...

    @abstractmethod
    async def verify_mfa(self, user_id: str, code: str, method: str = "totp") -> AuthResult:
        ...

    @abstractmethod
    async def enable_mfa(self, user_id: str, method: str = "totp") -> tuple[str, str]:  # secret, qr_code
        ...

    @abstractmethod
    async def disable_mfa(self, user_id: str) -> bool:
        ...


class TokenService(ABC):
    """JWT token service."""

    @abstractmethod
    def create_access_token(self, payload: TokenPayload) -> str:
        ...

    @abstractmethod
    def create_refresh_token(self, payload: TokenPayload) -> str:
        ...

    @abstractmethod
    def decode_token(self, token: str) -> TokenPayload | None:
        ...

    @abstractmethod
    def verify_token(self, token: str) -> bool:
        ...


class PermissionService(ABC):
    """Permission checking service."""

    @abstractmethod
    def check_permission(self, user: User, permission: Permission, org_id: str) -> bool:
        ...

    @abstractmethod
    def check_permission_any_org(self, user: User, permission: Permission) -> bool:
        ...

    @abstractmethod
    def get_user_roles(self, user_id: str) -> dict[str, Role]:
        ...

    @abstractmethod
    def get_user_permissions(self, user_id: str, org_id: str) -> set[Permission]:
        ...


class Authenticator(ABC):
    """Authentication interface."""

    @abstractmethod
    async def authenticate(self, api_key: str) -> tuple[str, str] | None:
        """Authenticate API key, return (user_id, tenant_id) or None."""
        ...

    @abstractmethod
    async def validate_token(self, token: str) -> dict | None:
        """Validate JWT token and return payload."""
        ...

    @abstractmethod
    async def create_api_key(self, user_id: str, tenant_id: str, scopes: list[str]) -> str:
        """Create a new API key."""
        ...

    @abstractmethod
    async def revoke_api_key(self, api_key: str) -> bool:
        """Revoke an API key."""
        ...