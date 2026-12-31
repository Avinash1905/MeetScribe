"""Data retention policies, legal holds, and cascading deletion manager."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Callable, Sequence
import uuid

from meetscribe.memory.base import MemoryKind, MemoryRecord


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DeletionStatus(str, Enum):
    """Execution states for a retention or right-to-be-forgotten request."""

    PENDING = "pending"
    COMPLETED = "completed"
    BLOCKED_BY_HOLD = "blocked_by_hold"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """Rule specifying how long records matching a scope may be kept."""

    policy_id: str
    retention_days: int
    workspace_id: str | None = None
    kinds: frozenset[MemoryKind] = field(default_factory=frozenset)
    required_tag: str | None = None
    priority: int = 0

    def __post_init__(self) -> None:
        if self.retention_days <= 0:
            raise ValueError("retention_days must be positive")

    def matches(self, record: MemoryRecord) -> bool:
        """Return True if this policy applies to `record`."""
        if self.workspace_id is not None and record.workspace_id != self.workspace_id:
            return False
        if self.kinds and record.kind not in self.kinds:
            return False
        if self.required_tag is not None and self.required_tag not in record.tags:
            return False
        return True

    def expiration_for(self, record: MemoryRecord) -> datetime:
        """Calculate the UTC expiration timestamp for `record`."""
        created = record.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return created + timedelta(days=self.retention_days)


@dataclass(frozen=True, slots=True)
class LegalHold:
    """Prevents deletion of all data tied to a meeting or workspace."""

    hold_id: str
    reason: str
    created_by: str
    created_at: datetime = field(default_factory=_utc_now)
    meeting_ids: frozenset[str] = field(default_factory=frozenset)
    workspace_id: str | None = None

    def protects(self, meeting_id: str, workspace_id: str | None = None) -> bool:
        """Return True if this hold blocks deletion of the given target."""
        if meeting_id in self.meeting_ids:
            return True
        if self.workspace_id is not None and self.workspace_id == workspace_id:
            return True
        return False


@dataclass(slots=True)
class DeletionRequest:
    """Tracks execution and verification of a meeting deletion request."""

    request_id: str
    meeting_id: str
    workspace_id: str
    requested_by: str
    reason: str
    status: DeletionStatus = DeletionStatus.PENDING
    requested_at: datetime = field(default_factory=_utc_now)
    completed_at: datetime | None = None
    removed_counts: dict[str, int] = field(default_factory=dict)
    error: str = ""


class RetentionManager:
    """Evaluates retention schedules, legal holds, and executes cascading purges."""

    def __init__(self, policies: Sequence[RetentionPolicy] = ()) -> None:
        self._policies: list[RetentionPolicy] = list(policies)
        self._holds: dict[str, LegalHold] = {}
        self._handlers: dict[str, Callable[[str], int]] = {}
        self._requests: list[DeletionRequest] = []

    def add_policy(self, policy: RetentionPolicy) -> None:
        """Register a retention policy rule."""
        self._policies.append(policy)
        self._policies.sort(key=lambda p: (-p.priority, p.policy_id))

    def register_deletion_handler(
        self, backend_name: str, handler: Callable[[str], int]
    ) -> None:
        """Register a backend callback returning deleted item count for a meeting ID."""
        if not backend_name:
            raise ValueError("backend_name cannot be empty")
        self._handlers[backend_name] = handler

    def place_hold(
        self,
        reason: str,
        created_by: str,
        meeting_ids: Sequence[str] = (),
        workspace_id: str | None = None,
    ) -> LegalHold:
        """Create and activate a new legal hold."""
        if not meeting_ids and not workspace_id:
            raise ValueError("Legal hold must specify at least one meeting or workspace")
        hold = LegalHold(
            hold_id=f"hold_{uuid.uuid4().hex[:10]}",
            reason=reason,
            created_by=created_by,
            meeting_ids=frozenset(meeting_ids),
            workspace_id=workspace_id,
        )
        self._holds[hold.hold_id] = hold
        return hold

    def release_hold(self, hold_id: str) -> bool:
        """Deactivate a legal hold by ID."""
        return self._holds.pop(hold_id, None) is not None

    def active_holds_for(
        self, meeting_id: str, workspace_id: str | None = None
    ) -> list[LegalHold]:
        """Return all active holds protecting a meeting or workspace."""
        return [
            hold
            for hold in self._holds.values()
            if hold.protects(meeting_id, workspace_id)
        ]

    def resolve_policy(self, record: MemoryRecord) -> RetentionPolicy | None:
        """Select the highest-priority matching policy for `record`."""
        for policy in self._policies:
            if policy.matches(record):
                return policy
        return None

    def find_expired(
        self, records: Sequence[MemoryRecord], as_of: datetime | None = None
    ) -> list[MemoryRecord]:
        """Return records past their policy expiration and not under legal hold."""
        now = as_of or _utc_now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        expired: list[MemoryRecord] = []
        for record in records:
            policy = self.resolve_policy(record)
            if policy is None:
                continue
            if self.active_holds_for(record.meeting_id, record.workspace_id):
                continue
            if policy.expiration_for(record) <= now:
                expired.append(record)
        return expired

    def delete_meeting(
        self,
        meeting_id: str,
        workspace_id: str,
        requested_by: str,
        reason: str = "retention_purge",
    ) -> DeletionRequest:
        """Execute cascading deletion across all registered backends if unblocked."""
        req = DeletionRequest(
            request_id=f"del_{uuid.uuid4().hex[:10]}",
            meeting_id=meeting_id,
            workspace_id=workspace_id,
            requested_by=requested_by,
            reason=reason,
        )
        holds = self.active_holds_for(meeting_id, workspace_id)
        if holds:
            hold_ids = ", ".join(h.hold_id for h in holds)
            req.status = DeletionStatus.BLOCKED_BY_HOLD
            req.error = f"Blocked by active legal hold(s): {hold_ids}"
            self._requests.append(req)
            return req

        try:
            for name, handler in self._handlers.items():
                req.removed_counts[name] = int(handler(meeting_id))
            req.status = DeletionStatus.COMPLETED
            req.completed_at = _utc_now()
        except Exception as exc:  # pragma: no cover - surfaced in request status
            req.status = DeletionStatus.FAILED
            req.error = str(exc)

        self._requests.append(req)
        return req

    def list_requests(self) -> list[DeletionRequest]:
        """Return immutable snapshot of recorded deletion requests."""
        return list(self._requests)
