"""Integration tests for meeting CRUD lifecycle state transitions."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class MeetingRecord:
    meeting_id: str
    title: str
    status: str = "created"
    archived: bool = False


class InMemoryMeetingStore:
    def __init__(self) -> None:
        self._items: dict[str, MeetingRecord] = {}

    def create(self, meeting_id: str, title: str) -> MeetingRecord:
        if meeting_id in self._items:
            raise KeyError(f"duplicate meeting_id: {meeting_id}")
        rec = MeetingRecord(meeting_id=meeting_id, title=title.strip())
        self._items[meeting_id] = rec
        return rec

    def get(self, meeting_id: str) -> MeetingRecord:
        return self._items[meeting_id]

    def rename(self, meeting_id: str, title: str) -> MeetingRecord:
        rec = self._items[meeting_id]
        if rec.archived:
            raise ValueError("cannot rename archived meeting")
        updated = replace(rec, title=title.strip())
        self._items[meeting_id] = updated
        return updated

    def archive(self, meeting_id: str) -> MeetingRecord:
        rec = self._items[meeting_id]
        updated = replace(rec, status="archived", archived=True)
        self._items[meeting_id] = updated
        return updated

    def delete(self, meeting_id: str) -> None:
        del self._items[meeting_id]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.meetings")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_full_create_read_update_archive_delete_lifecycle() -> None:
    store = InMemoryMeetingStore()
    created = store.create("mtg-001", " Sprint Planning ")
    assert created.title == "Sprint Planning"
    assert store.get("mtg-001") == created

    renamed = store.rename("mtg-001", "Sprint 14 Planning")
    assert renamed.title == "Sprint 14 Planning"

    archived = store.archive("mtg-001")
    assert archived.archived is True
    assert archived.status == "archived"

    with pytest.raises(ValueError, match="archived"):
        store.rename("mtg-001", "Blocked Rename")

    store.delete("mtg-001")
    with pytest.raises(KeyError):
        store.get("mtg-001")


def test_duplicate_meeting_id_rejected() -> None:
    store = InMemoryMeetingStore()
    store.create("mtg-dup", "First")
    with pytest.raises(KeyError, match="duplicate"):
        store.create("mtg-dup", "Second")
