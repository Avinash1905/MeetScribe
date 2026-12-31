"""Cross-meeting follow-up and action-item lifecycle tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
import re
from typing import Mapping, Sequence
import uuid

_WORD_RE = re.compile(r"[a-z0-9]+")


def _title_tokens(text: str) -> frozenset[str]:
    return frozenset(tok for tok in _WORD_RE.findall(text.lower()) if len(tok) > 1)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class FollowUpStatus(str, Enum):
    """Lifecycle states for a cross-meeting follow-up item."""

    OPEN = "open"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    DONE = "done"
    CANCELLED = "cancelled"


_TERMINAL_STATUSES = frozenset({FollowUpStatus.DONE, FollowUpStatus.CANCELLED})


@dataclass(frozen=True, slots=True)
class StatusTransition:
    """Audit record for a single follow-up status change."""

    from_status: FollowUpStatus
    to_status: FollowUpStatus
    changed_at: datetime
    meeting_id: str | None = None
    note: str = ""


@dataclass(slots=True)
class FollowUpItem:
    """Action item tracked across one or more meetings."""

    item_id: str
    title: str
    owner: str
    source_meeting_id: str
    due_date: date | None = None
    status: FollowUpStatus = FollowUpStatus.OPEN
    priority: str = "medium"
    mentioned_in_meetings: list[str] = field(default_factory=list)
    history: list[StatusTransition] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_meeting_id not in self.mentioned_in_meetings:
            self.mentioned_in_meetings.append(self.source_meeting_id)

    @property
    def is_open(self) -> bool:
        """True when the item has not reached a terminal status."""
        return self.status not in _TERMINAL_STATUSES

    def is_overdue(self, as_of: date | None = None) -> bool:
        """Return True if open and past `due_date`."""
        if not self.is_open or self.due_date is None:
            return False
        reference = as_of or date.today()
        return self.due_date < reference


class FollowUpTracker:
    """Tracks follow-ups across meetings with similarity-based deduplication."""

    def __init__(self, similarity_threshold: float = 0.6) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must lie in (0.0, 1.0]")
        self.similarity_threshold = similarity_threshold
        self._items: dict[str, FollowUpItem] = {}

    def __len__(self) -> int:
        return len(self._items)

    def get(self, item_id: str) -> FollowUpItem | None:
        """Return a follow-up by ID."""
        return self._items.get(item_id)

    def find_matching(self, title: str, owner: str) -> FollowUpItem | None:
        """Find an existing open item for the same owner with similar title."""
        target_tokens = _title_tokens(title)
        owner_norm = owner.strip().lower()
        best_item: FollowUpItem | None = None
        best_score = 0.0
        for item in self._items.values():
            if not item.is_open or item.owner.strip().lower() != owner_norm:
                continue
            score = _jaccard(target_tokens, _title_tokens(item.title))
            if score >= self.similarity_threshold and score > best_score:
                best_score = score
                best_item = item
        return best_item

    def record(
        self,
        title: str,
        owner: str,
        meeting_id: str,
        due_date: date | None = None,
        priority: str = "medium",
        metadata: Mapping[str, object] | None = None,
        deduplicate: bool = True,
    ) -> tuple[FollowUpItem, bool]:
        """Record a follow-up item. Returns `(item, was_created)`."""
        if deduplicate:
            existing = self.find_matching(title, owner)
            if existing is not None:
                if meeting_id not in existing.mentioned_in_meetings:
                    existing.mentioned_in_meetings.append(meeting_id)
                if due_date is not None and (
                    existing.due_date is None or due_date < existing.due_date
                ):
                    existing.due_date = due_date
                if metadata:
                    existing.metadata.update(metadata)
                return existing, False

        item_id = f"fu_{uuid.uuid4().hex[:10]}"
        item = FollowUpItem(
            item_id=item_id,
            title=title.strip(),
            owner=owner.strip(),
            source_meeting_id=meeting_id,
            due_date=due_date,
            priority=priority,
            metadata=dict(metadata or {}),
        )
        self._items[item_id] = item
        return item, True

    def transition(
        self,
        item_id: str,
        new_status: FollowUpStatus,
        meeting_id: str | None = None,
        note: str = "",
    ) -> FollowUpItem:
        """Update an item's status and append a transition history entry."""
        item = self._items.get(item_id)
        if item is None:
            raise KeyError(f"Unknown follow-up item: {item_id}")
        if item.status == new_status:
            return item
        item.history.append(
            StatusTransition(
                from_status=item.status,
                to_status=new_status,
                changed_at=datetime.now(timezone.utc),
                meeting_id=meeting_id,
                note=note,
            )
        )
        item.status = new_status
        if meeting_id and meeting_id not in item.mentioned_in_meetings:
            item.mentioned_in_meetings.append(meeting_id)
        return item

    def list_open(self, owner: str | None = None) -> list[FollowUpItem]:
        """List open follow-ups sorted by due date (earliest first)."""
        owner_norm = owner.strip().lower() if owner else None
        items = [
            item
            for item in self._items.values()
            if item.is_open
            and (owner_norm is None or item.owner.strip().lower() == owner_norm)
        ]
        items.sort(key=lambda i: (i.due_date is None, i.due_date or date.max, i.item_id))
        return items

    def list_overdue(self, as_of: date | None = None) -> list[FollowUpItem]:
        """List all open items whose due date precedes `as_of`."""
        reference = as_of or date.today()
        return [item for item in self.list_open() if item.is_overdue(reference)]

    def owner_summary(self, as_of: date | None = None) -> dict[str, dict[str, int]]:
        """Aggregate open, overdue, blocked, and done counts per owner."""
        reference = as_of or date.today()
        summary: dict[str, dict[str, int]] = {}
        for item in self._items.values():
            bucket = summary.setdefault(
                item.owner, {"open": 0, "overdue": 0, "blocked": 0, "done": 0}
            )
            if item.is_open:
                bucket["open"] += 1
            if item.is_overdue(reference):
                bucket["overdue"] += 1
            if item.status == FollowUpStatus.BLOCKED:
                bucket["blocked"] += 1
            if item.status == FollowUpStatus.DONE:
                bucket["done"] += 1
        return summary

    def build_agenda_brief(
        self, participants: Sequence[str], as_of: date | None = None
    ) -> list[dict[str, object]]:
        """Produce carry-over agenda items relevant to the given participants."""
        allowed = {p.strip().lower() for p in participants}
        reference = as_of or date.today()
        brief: list[dict[str, object]] = []
        for item in self.list_open():
            if item.owner.strip().lower() not in allowed:
                continue
            brief.append(
                {
                    "item_id": item.item_id,
                    "title": item.title,
                    "owner": item.owner,
                    "status": item.status.value,
                    "due_date": item.due_date.isoformat() if item.due_date else None,
                    "overdue": item.is_overdue(reference),
                    "meetings_count": len(item.mentioned_in_meetings),
                }
            )
        return brief
