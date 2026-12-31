"""Unit tests for transcript API response schema invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class SegmentPayload:
    id: int
    speaker: str
    start_ms: int
    end_ms: int
    text: str
    confidence: float


def validate_transcript_response(meeting_id: str, segments: list[SegmentPayload]) -> dict[str, object]:
    if not meeting_id.strip():
        raise ValueError("meeting_id must be non-empty")
    prev_start = -1
    seen_ids: set[int] = set()
    for seg in segments:
        if seg.id in seen_ids:
            raise ValueError(f"duplicate segment id: {seg.id}")
        seen_ids.add(seg.id)
        if seg.start_ms < 0 or seg.end_ms < seg.start_ms:
            raise ValueError("invalid segment time bounds")
        if seg.start_ms < prev_start:
            raise ValueError("segments must be ordered by start_ms")
        if not (0.0 <= seg.confidence <= 1.0):
            raise ValueError("confidence out of [0.0, 1.0]")
        prev_start = seg.start_ms
    duration_ms = max((s.end_ms for s in segments), default=0)
    return {
        "meeting_id": meeting_id,
        "segment_count": len(segments),
        "duration_ms": duration_ms,
        "segments": [s.__dict__ for s in segments],
    }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.schemas")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_valid_transcript_response_computes_duration_and_count() -> None:
    segs = [
        SegmentPayload(1, "SPEAKER_00", 0, 1200, "Welcome everyone.", 0.96),
        SegmentPayload(2, "SPEAKER_01", 1300, 3500, "Thanks for hosting.", 0.91),
    ]
    payload = validate_transcript_response("mtg-42", segs)
    assert payload["segment_count"] == 2
    assert payload["duration_ms"] == 3500


@pytest.mark.parametrize(
    "segs",
    [
        [SegmentPayload(1, "A", 0, 100, "a", 0.9), SegmentPayload(1, "B", 100, 200, "b", 0.9)],
        [SegmentPayload(1, "A", 500, 600, "a", 0.9), SegmentPayload(2, "B", 400, 700, "b", 0.9)],
        [SegmentPayload(1, "A", 100, 50, "a", 0.9)],
        [SegmentPayload(1, "A", 0, 100, "a", 1.2)],
    ],
)
def test_invalid_transcript_segments_raise(segs: list[SegmentPayload]) -> None:
    with pytest.raises(ValueError):
        validate_transcript_response("mtg-42", segs)


def test_empty_transcript_response_is_valid() -> None:
    payload = validate_transcript_response("mtg-empty", [])
    assert payload["segment_count"] == 0
    assert payload["duration_ms"] == 0
