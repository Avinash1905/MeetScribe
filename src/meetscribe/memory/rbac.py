"""Workspace and meeting-level RBAC access policy for MeetScribe."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence, TypeVar

T = TypeVar("T")


class Permission(str, Enum):
    """Fine-grained capabilities enforced across MeetScribe resources."""

    MEETING_READ = "meeting:read"
    MEETING_SEARCH = "meeting:search"
    MEETING_WRITE = "meeting:write"
    MEETING_DELETE = "meeting:delete"
    MEETING_EXPORT = "meeting:export"
    MEETING_SHARE = "meeting:share"
    INTEGRATION_MANAGE = "integration:manage"
    POLICY_MANAGE = "policy:manage"
    AUDIT_READ = "audit:read"


class Role(str, Enum):
    """Standard workspace membership roles."""

    OWNER = "owner"
    ADMIN = "admin"
    EDITOR = "editor"
    MEMBER = "member"
    VIEWER = "viewer"
    GUEST = "guest"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.OWNER: frozenset(Permission),
    Role.ADMIN: frozenset(Permission) - {Permission.POLICY_MANAGE},
    Role.EDITOR: frozenset(
        {
            Permission.MEETING_READ,
            Permission.MEETING_SEARCH,
            Permission.MEETING_WRITE,
            Permission.MEETING_EXPORT,
            Permission.MEETING_SHARE,
        }
    ),
    Role.MEMBER: frozenset(
        {
            Permission.MEETING_READ,
            Permission.MEETING_SEARCH,
            Permission.MEETING_WRITE,
        }
    ),
    Role.VIEWER: frozenset({Permission.MEETING_READ, Permission.MEETING_SEARCH}),
    Role.GUEST: frozenset({Permission.MEETING_READ}),
}


class AccessDeniedError(PermissionError):
    """Raised when a principal lacks permission for a requested action."""

    def __init__(self, decision: AccessDecision) -> None:
        self.decision = decision
        super().__init__(
            f"Access denied for user={decision.user_id!r} "
            f"permission={decision.permission.value!r}: {decision.reason}"
        )


@dataclass(frozen=True, slots=True)
class Principal:
    """Authenticated caller identity evaluated against RBAC policies."""

    user_id: str
    workspace_roles: dict[str, Role] = field(default_factory=dict)
    is_service_admin: bool = False


@dataclass(frozen=True, slots=True)
class MeetingACL:
    """Per-meeting access control overrides supplementing workspace roles."""

    meeting_id: str
    workspace_id: str
    restricted: bool = False
    allowed_users: frozenset[str] = field(default_factory=frozenset)
    denied_users: frozenset[str] = field(default_factory=frozenset)
    extra_grants: dict[str, frozenset[Permission]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AccessDecision:
    """Auditable outcome returned by an RBAC evaluation."""

    allowed: bool
    user_id: str
    workspace_id: str
    permission: Permission
    reason: str
    meeting_id: str | None = None


class RBACPolicy:
    """Evaluates role assignments and meeting ACLs for authorization checks."""

    def __init__(
        self, role_matrix: dict[Role, frozenset[Permission]] | None = None
    ) -> None:
        self._role_matrix = dict(role_matrix or ROLE_PERMISSIONS)
        self._workspace_roles: dict[str, dict[str, Role]] = {}
        self._meeting_acls: dict[str, MeetingACL] = {}

    def assign_role(self, workspace_id: str, user_id: str, role: Role) -> None:
        """Grant `role` to `user_id` within `workspace_id`."""
        self._workspace_roles.setdefault(workspace_id, {})[user_id] = role

    def revoke_role(self, workspace_id: str, user_id: str) -> bool:
        """Remove a user's role within `workspace_id`."""
        members = self._workspace_roles.get(workspace_id)
        if not members:
            return False
        return members.pop(user_id, None) is not None

    def set_meeting_acl(self, acl: MeetingACL) -> None:
        """Register or replace an ACL override for a meeting."""
        self._meeting_acls[acl.meeting_id] = acl

    def get_role(self, principal: Principal, workspace_id: str) -> Role | None:
        """Resolve effective workspace role from registry or principal claim."""
        registered = self._workspace_roles.get(workspace_id, {}).get(principal.user_id)
        if registered is not None:
            return registered
        return principal.workspace_roles.get(workspace_id)

    def evaluate(
        self,
        principal: Principal,
        workspace_id: str,
        permission: Permission,
        meeting_id: str | None = None,
    ) -> AccessDecision:
        """Check whether `principal` holds `permission` on the target scope."""
        if principal.is_service_admin:
            return AccessDecision(
                allowed=True,
                user_id=principal.user_id,
                workspace_id=workspace_id,
                permission=permission,
                meeting_id=meeting_id,
                reason="service_admin_bypass",
            )

        acl = self._meeting_acls.get(meeting_id) if meeting_id else None
        if acl is not None and principal.user_id in acl.denied_users:
            return AccessDecision(
                allowed=False,
                user_id=principal.user_id,
                workspace_id=workspace_id,
                permission=permission,
                meeting_id=meeting_id,
                reason="explicit_meeting_deny",
            )

        if acl is not None and permission in acl.extra_grants.get(principal.user_id, ()):
            return AccessDecision(
                allowed=True,
                user_id=principal.user_id,
                workspace_id=workspace_id,
                permission=permission,
                meeting_id=meeting_id,
                reason="explicit_meeting_grant",
            )

        role = self.get_role(principal, workspace_id)
        if role is None:
            return AccessDecision(
                allowed=False,
                user_id=principal.user_id,
                workspace_id=workspace_id,
                permission=permission,
                meeting_id=meeting_id,
                reason="no_workspace_membership",
            )

        if acl is not None and acl.restricted:
            if (
                role not in (Role.OWNER, Role.ADMIN)
                and principal.user_id not in acl.allowed_users
            ):
                return AccessDecision(
                    allowed=False,
                    user_id=principal.user_id,
                    workspace_id=workspace_id,
                    permission=permission,
                    meeting_id=meeting_id,
                    reason="restricted_meeting_acl",
                )

        granted = self._role_matrix.get(role, frozenset())
        if permission in granted:
            return AccessDecision(
                allowed=True,
                user_id=principal.user_id,
                workspace_id=workspace_id,
                permission=permission,
                meeting_id=meeting_id,
                reason=f"granted_by_role:{role.value}",
            )
        return AccessDecision(
            allowed=False,
            user_id=principal.user_id,
            workspace_id=workspace_id,
            permission=permission,
            meeting_id=meeting_id,
            reason=f"role_lacks_permission:{role.value}",
        )

    def authorize(
        self,
        principal: Principal,
        workspace_id: str,
        permission: Permission,
        meeting_id: str | None = None,
    ) -> AccessDecision:
        """Evaluate access and raise `AccessDeniedError` when disallowed."""
        decision = self.evaluate(principal, workspace_id, permission, meeting_id)
        if not decision.allowed:
            raise AccessDeniedError(decision)
        return decision

    def filter_allowed_meetings(
        self,
        principal: Principal,
        workspace_id: str,
        meeting_ids: Sequence[str],
        permission: Permission = Permission.MEETING_READ,
    ) -> list[str]:
        """Return subset of `meeting_ids` the principal is permitted to access."""
        return [
            mid
            for mid in meeting_ids
            if self.evaluate(principal, workspace_id, permission, mid).allowed
        ]
