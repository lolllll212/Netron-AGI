"""
Enterprise Authentication Domain Entities.

Multi-tenant authentication with JWT, RBAC, and organization support.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from nexus.domain.entities.conversation import MessageRole


class Role(str, Enum):
    """System roles with hierarchical permissions."""

    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"
    DEVELOPER = "developer"
    # System roles
    SYSTEM = "system"
    ANONYMOUS = "anonymous"


class Permission(str, Enum):
    """Granular permissions for resources."""

    # Organization
    ORG_CREATE = "org:create"
    ORG_READ = "org:read"
    ORG_UPDATE = "org:update"
    ORG_DELETE = "org:delete"
    ORG_MANAGE_MEMBERS = "org:manage_members"
    ORG_MANAGE_BILLING = "org:manage_billing"

    # Projects
    PROJECT_CREATE = "project:create"
    PROJECT_READ = "project:read"
    PROJECT_UPDATE = "project:update"
    PROJECT_DELETE = "project:delete"
    PROJECT_SHARE = "project:share"

    # Conversations
    CONV_CREATE = "conversation:create"
    CONV_READ = "conversation:read"
    CONV_UPDATE = "conversation:update"
    CONV_DELETE = "conversation:delete"
    CONV_SHARE = "conversation:share"
    CONV_EXPORT = "conversation:export"

    # Tools & Skills
    TOOL_EXECUTE = "tool:execute"
    TOOL_CREATE = "tool:create"
    TOOL_INSTALL = "tool:install"
    SKILL_INSTALL = "skill:install"
    SKILL_CREATE = "skill:create"

    # Memory
    MEMORY_READ = "memory:read"
    MEMORY_WRITE = "memory:write"
    MEMORY_DELETE = "memory:delete"
    MEMORY_SEARCH = "memory:search"

    # Admin
    ADMIN_USERS = "admin:users"
    ADMIN_ORGS = "admin:orgs"
    ADMIN_SYSTEM = "admin:system"
    ADMIN_ANALYTICS = "admin:analytics"
    ADMIN_AUDIT = "admin:audit"

    # API Keys
    API_KEY_CREATE = "apikey:create"
    API_KEY_READ = "apikey:read"
    API_KEY_REVOKE = "apikey:revoke"


ROLE_PERMISSIONS: dict[Role, set[Permission]] = {
    Role.OWNER: set(Permission),
    Role.ADMIN: {
        Permission.ORG_READ,
        Permission.ORG_UPDATE,
        Permission.ORG_MANAGE_MEMBERS,
        Permission.ORG_MANAGE_BILLING,
        Permission.PROJECT_CREATE,
        Permission.PROJECT_READ,
        Permission.PROJECT_UPDATE,
        Permission.PROJECT_DELETE,
        Permission.PROJECT_SHARE,
        Permission.CONV_CREATE,
        Permission.CONV_READ,
        Permission.CONV_UPDATE,
        Permission.CONV_DELETE,
        Permission.CONV_SHARE,
        Permission.CONV_EXPORT,
        Permission.TOOL_EXECUTE,
        Permission.TOOL_CREATE,
        Permission.TOOL_INSTALL,
        Permission.SKILL_INSTALL,
        Permission.SKILL_CREATE,
        Permission.MEMORY_READ,
        Permission.MEMORY_WRITE,
        Permission.MEMORY_DELETE,
        Permission.MEMORY_SEARCH,
        Permission.ADMIN_USERS,
        Permission.ADMIN_ANALYTICS,
        Permission.ADMIN_AUDIT,
        Permission.API_KEY_CREATE,
        Permission.API_KEY_READ,
        Permission.API_KEY_REVOKE,
    },
    Role.DEVELOPER: {
        Permission.ORG_READ,
        Permission.PROJECT_CREATE,
        Permission.PROJECT_READ,
        Permission.PROJECT_UPDATE,
        Permission.PROJECT_SHARE,
        Permission.CONV_CREATE,
        Permission.CONV_READ,
        Permission.CONV_UPDATE,
        Permission.CONV_SHARE,
        Permission.CONV_EXPORT,
        Permission.TOOL_EXECUTE,
        Permission.TOOL_CREATE,
        Permission.TOOL_INSTALL,
        Permission.SKILL_INSTALL,
        Permission.MEMORY_READ,
        Permission.MEMORY_WRITE,
        Permission.MEMORY_SEARCH,
        Permission.API_KEY_CREATE,
        Permission.API_KEY_READ,
    },
    Role.MEMBER: {
        Permission.ORG_READ,
        Permission.PROJECT_READ,
        Permission.PROJECT_UPDATE,
        Permission.CONV_CREATE,
        Permission.CONV_READ,
        Permission.CONV_UPDATE,
        Permission.CONV_SHARE,
        Permission.TOOL_EXECUTE,
        Permission.TOOL_INSTALL,
        Permission.SKILL_INSTALL,
        Permission.MEMORY_READ,
        Permission.MEMORY_SEARCH,
    },
    Role.VIEWER: {
        Permission.ORG_READ,
        Permission.PROJECT_READ,
        Permission.CONV_READ,
        Permission.CONV_SHARE,
        Permission.MEMORY_READ,
        Permission.MEMORY_SEARCH,
    },
    Role.SYSTEM: set(Permission),
    Role.ANONYMOUS: set(),
}


@dataclass(frozen=True, slots=True)
class User:
    """User entity with multi-tenant support."""

    id: str = field(default_factory=lambda: f"usr_{uuid4().hex[:16]}")
    email: str = ""
    username: str = ""
    full_name: str | None = None
    avatar_url: str | None = None
    password_hash: str = ""
    is_active: bool = True
    is_verified: bool = False
    mfa_enabled: bool = False
    mfa_secret: str | None = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    last_login_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def has_permission(self, permission: Permission, org_roles: dict[str, Role]) -> bool:
        """Check if user has permission in any organization."""
        for role in org_roles.values():
            if permission in ROLE_PERMISSIONS.get(role, set()):
                return True
        return False

    def get_highest_role(self, org_roles: dict[str, Role]) -> Role:
        """Get the highest role across all organizations."""
        role_hierarchy = [
            Role.OWNER,
            Role.ADMIN,
            Role.DEVELOPER,
            Role.MEMBER,
            Role.VIEWER,
        ]
        for role in role_hierarchy:
            if role in org_roles.values():
                return role
        return Role.ANONYMOUS


@dataclass(frozen=True, slots=True)
class Organization:
    """Organization/tenant entity."""

    id: str = field(default_factory=lambda: f"org_{uuid4().hex[:16]}")
    name: str = ""
    slug: str = ""
    description: str | None = None
    logo_url: str | None = None
    owner_id: str = ""
    plan: str = "free"  # free, pro, enterprise
    max_users: int = 10
    max_projects: int = 5
    max_conversations_per_project: int = 100
    settings: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    is_active: bool = True


@dataclass(frozen=True, slots=True)
class OrganizationMember:
    """User membership in an organization."""

    id: str = field(default_factory=lambda: f"mem_{uuid4().hex[:16]}")
    organization_id: str = ""
    user_id: str = ""
    role: Role = Role.MEMBER
    invited_by: str | None = None
    invited_at: datetime = field(default_factory=datetime.utcnow)
    joined_at: datetime | None = None
    is_active: bool = True


@dataclass(frozen=True, slots=True)
class Project:
    """Project within an organization."""

    id: str = field(default_factory=lambda: f"prj_{uuid4().hex[:16]}")
    organization_id: str = ""
    name: str = ""
    description: str | None = None
    visibility: str = "private"  # private, org, public
    owner_id: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    archived_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ProjectMember:
    """User membership in a project."""

    id: str = field(default_factory=lambda: f"pm_{uuid4().hex[:16]}")
    project_id: str = ""
    user_id: str = ""
    role: Role = Role.MEMBER
    joined_at: datetime = field(default_factory=datetime.utcnow)


@dataclass(frozen=True, slots=True)
class APIKey:
    """API key for programmatic access."""

    id: str = field(default_factory=lambda: f"key_{uuid4().hex[:24]}")
    name: str = ""
    key_hash: str = ""
    key_prefix: str = ""  # First 8 chars for display
    organization_id: str = ""
    user_id: str = ""
    scopes: list[str] = field(default_factory=list)
    expires_at: datetime | None = None
    last_used_at: datetime | None = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    revoked_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class Session:
    """User session with device tracking."""

    id: str = field(default_factory=lambda: f"ses_{uuid4().hex[:24]}")
    user_id: str = ""
    organization_id: str | None = None
    device_id: str | None = None
    device_name: str | None = None
    ip_address: str | None = None
    user_agent: str | None = None
    access_token: str = ""
    refresh_token: str = ""
    expires_at: datetime = field(default_factory=lambda: datetime.utcnow())
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_activity_at: datetime = field(default_factory=datetime.utcnow)
    revoked_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class AuditLog:
    """Audit log entry for compliance."""

    id: str = field(default_factory=lambda: f"aud_{uuid4().hex[:16]}")
    organization_id: str | None = None
    user_id: str | None = None
    action: str = ""
    resource_type: str = ""
    resource_id: str | None = None
    old_values: dict[str, Any] | None = None
    new_values: dict[str, Any] | None = None
    ip_address: str | None = None
    user_agent: str | None = None
    success: bool = True
    error_message: str | None = None
    created_at: datetime = field(default_factory=datetime.utcnow)