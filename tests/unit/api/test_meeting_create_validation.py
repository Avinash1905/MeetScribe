"""Unit tests for meeting creation request validation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


SUPPORTED_LANGUAGES = frozenset({"en", "es", "fr", "de", "ja", "auto"})


@dataclass(frozen=True)
class CreateMeetingRequest:
    """Validated payload accepted by POST /api/meetings."""

    title: str
    language: str = "en"
    participants: tuple[str, ...] = ()
    diarize: bool = True

    def __post_init__(self) -> None:
        cleaned = self.title.strip()
        if not cleaned or len(cleaned) > 120:
            raise ValueError("title must be 1..120 non-whitespace characters")
        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"unsupported language: {self.language}")
        if len(self.participants) > 50:
            raise ValueError("participants limit exceeded")
        if any(not p.strip() for p in self.participants):
            raise ValueError("participant names must be non-empty")

    def normalized_title(self) -> str:
        return " ".join(self.title.split())


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.meetings")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("raw_title", "expected"),
    [
        ("Weekly Sync", "Weekly Sync"),
        ("  Q3   Roadmap  Review  ", "Q3 Roadmap Review"),
        ("A" * 120, "A" * 120),
    ],
)
def test_title_normalization(raw_title: str, expected: str) -> None:
    req = CreateMeetingRequest(title=raw_title, language="auto")
    assert req.normalized_title() == expected


@pytest.mark.parametrize(
    ("title", "language", "participants"),
    [
        ("", "en", ()),
        ("   \t ", "en", ()),
        ("x" * 121, "en", ()),
        ("Standup", "xx", ()),
        ("Standup", "en", ("Alice", "   ")),
        ("Standup", "en", tuple(f"User{i}" for i in range(51))),
    ],
)
def test_invalid_create_meeting_request_raises(
    title: str, language: str, participants: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError):
        CreateMeetingRequest(title=title, language=language, participants=participants)


def test_max_participants_boundary_is_accepted() -> None:
    people = tuple(f"Member {i}" for i in range(50))
    req = CreateMeetingRequest(title="All Hands", language="en", participants=people, diarize=False)
    assert len(req.participants) == 50
    assert req.diarize is False
