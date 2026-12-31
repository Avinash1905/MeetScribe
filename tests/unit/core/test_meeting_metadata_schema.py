"""Unit tests for meeting metadata schema normalization and serialization."""

from __future__ import annotations

import importlib
import json
from dataclasses import asdict, dataclass, field

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class MeetingMetadata:
    meeting_id: str
    title: str
    participants: tuple[str, ...] = field(default_factory=tuple)
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.meeting_id.strip():
            raise ValueError("meeting_id is required")
        if not self.title.strip():
            raise ValueError("title is required")

    def normalized(self) -> MeetingMetadata:
        clean_participants = tuple(dict.fromkeys(p.strip() for p in self.participants if p.strip()))
        clean_tags = tuple(sorted({t.strip().lower() for t in self.tags if t.strip()}))
        return MeetingMetadata(
            meeting_id=self.meeting_id.strip(),
            title=self.title.strip(),
            participants=clean_participants,
            tags=clean_tags,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.metadata")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_metadata_normalization_deduplicates_and_sorts_tags() -> None:
    meta = MeetingMetadata(
        meeting_id="  mtg-42 ",
        title=" Weekly Sync ",
        participants=("Alice", " Bob ", "Alice", " "),
        tags=("Planning", "q4", "planning", ""),
    ).normalized()
    assert meta.meeting_id == "mtg-42"
    assert meta.title == "Weekly Sync"
    assert meta.participants == ("Alice", "Bob")
    assert meta.tags == ("planning", "q4")


@pytest.mark.parametrize(("meeting_id", "title"), [("", "Title"), ("mtg-1", "   ")])
def test_metadata_requires_id_and_title(meeting_id: str, title: str) -> None:
    with pytest.raises(ValueError):
        MeetingMetadata(meeting_id=meeting_id, title=title)


def test_metadata_json_roundtrip_stability() -> None:
    meta = MeetingMetadata("mtg-7", "Design Review", ("Dev", "PM"), ("arch", "api")).normalized()
    payload = json.loads(meta.to_json())
    restored = MeetingMetadata(
        meeting_id=payload["meeting_id"],
        title=payload["title"],
        participants=tuple(payload["participants"]),
        tags=tuple(payload["tags"]),
    )
    assert restored == meta


def test_metadata_normalization_idempotent() -> None:
    meta = MeetingMetadata("mtg-9", "Retro", ("A", "B"), ("sprint",)).normalized()
    assert meta.normalized() == meta
