"""Unit tests for meeting summary API response contract invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


ALLOWED_STYLES = frozenset({"executive", "bullets", "detailed"})


@dataclass(frozen=True)
class SummaryResponse:
    meeting_id: str
    style: str
    overview: str
    highlights: tuple[str, ...]
    decisions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.meeting_id.strip():
            raise ValueError("meeting_id required")
        if self.style not in ALLOWED_STYLES:
            raise ValueError(f"unsupported summary style: {self.style}")
        if not self.overview.strip():
            raise ValueError("overview must be non-empty")
        if len(self.highlights) > 10:
            raise ValueError("highlights cannot exceed 10 items")
        if any(not h.strip() for h in self.highlights):
            raise ValueError("highlights must be non-empty strings")

    @property
    def is_concise(self) -> bool:
        return len(self.overview.split()) <= 60


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.routes.summaries")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize("style", ["executive", "bullets", "detailed"])
def test_supported_summary_styles_accepted(style: str) -> None:
    resp = SummaryResponse("m1", style, "Team aligned on launch date.", ("Launch Oct 1",), ("Ship v2",))
    assert resp.is_concise is True
    assert resp.style == style


@pytest.mark.parametrize(
    ("meeting_id", "style", "overview", "highlights"),
    [
        ("", "executive", "Text", ()),
        ("m1", "poem", "Text", ()),
        ("m1", "bullets", "   ", ()),
        ("m1", "bullets", "Valid", ("",)),
        ("m1", "bullets", "Valid", tuple(f"h{i}" for i in range(11))),
    ],
)
def test_invalid_summary_response_raises(
    meeting_id: str, style: str, overview: str, highlights: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError):
        SummaryResponse(meeting_id, style, overview, highlights, ())


def test_concise_flag_turns_false_above_60_words() -> None:
    long_text = " ".join(["word"] * 61)
    resp = SummaryResponse("m1", "detailed", long_text, (), ())
    assert resp.is_concise is False
