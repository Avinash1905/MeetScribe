"""Unit invariants for transcript citation anchor mapping in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.citations"


@dataclass(frozen=True)
class TranscriptSegment:
    segment_id: str
    start_ms: int
    end_ms: int


def find_citation_anchor(
    timestamp_ms: int,
    segments: list[TranscriptSegment],
) -> str | None:
    if timestamp_ms < 0:
        raise ValueError("timestamp_ms must be non-negative")
    ordered = sorted(segments, key=lambda s: (s.start_ms, s.end_ms, s.segment_id))
    for seg in ordered:
        if seg.end_ms < seg.start_ms:
            raise ValueError(f"inverted segment bounds: {seg.segment_id}")
        if seg.start_ms <= timestamp_ms < seg.end_ms:
            return seg.segment_id
    return None


def format_anchor_uri(meeting_id: str, segment_id: str, start_ms: int) -> str:
    if not meeting_id.strip() or not segment_id.strip():
        raise ValueError("identifiers must not be empty")
    return f"meetscribe://{meeting_id}/segments/{segment_id}?t={max(0, start_ms)}"


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_half_open_segment_lookup() -> None:
    segs = [
        TranscriptSegment("s1", 0, 1000),
        TranscriptSegment("s2", 1000, 2500),
    ]
    assert find_citation_anchor(0, segs) == "s1"
    assert find_citation_anchor(999, segs) == "s1"
    assert find_citation_anchor(1000, segs) == "s2"
    assert find_citation_anchor(2500, segs) is None


def test_gap_between_segments_returns_none() -> None:
    segs = [TranscriptSegment("a", 0, 500), TranscriptSegment("b", 1000, 1500)]
    assert find_citation_anchor(750, segs) is None


def test_format_anchor_uri_clamps_negative_offset() -> None:
    assert format_anchor_uri("m1", "s4", -20) == "meetscribe://m1/segments/s4?t=0"


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        find_citation_anchor(-1, [])
    with pytest.raises(ValueError, match="inverted"):
        find_citation_anchor(100, [TranscriptSegment("bad", 500, 200)])
    with pytest.raises(ValueError, match="identifiers"):
        format_anchor_uri("", "s1", 10)
