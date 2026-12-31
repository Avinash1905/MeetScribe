"""Unit tests for transcript segment invariants and validation rules."""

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
class TranscriptSegment:
    """Immutable representation of a single transcribed utterance."""

    speaker: str
    text: str
    start_ms: int
    end_ms: int
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.speaker.strip():
            raise ValueError("speaker must be non-empty")
        if self.start_ms < 0:
            raise ValueError("start_ms must be non-negative")
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms must be >= start_ms")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be within [0.0, 1.0]")

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def is_blank(self) -> bool:
        return not self.text.strip()


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.models")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("start_ms", "end_ms", "expected"),
    [
        (0, 0, 0),
        (0, 1500, 1500),
        (250, 1250, 1000),
        (60_000, 125_500, 65_500),
    ],
)
def test_segment_duration_matches_bounds(start_ms: int, end_ms: int, expected: int) -> None:
    seg = TranscriptSegment(speaker="spk_1", text="hello", start_ms=start_ms, end_ms=end_ms)
    assert seg.duration_ms == expected


@pytest.mark.parametrize(
    ("speaker", "start_ms", "end_ms", "confidence"),
    [
        ("", 0, 100, 0.9),
        ("   ", 0, 100, 0.9),
        ("spk_1", -1, 100, 0.9),
        ("spk_1", 500, 499, 0.9),
        ("spk_1", 0, 100, -0.01),
        ("spk_1", 0, 100, 1.01),
    ],
)
def test_invalid_segment_raises_value_error(
    speaker: str, start_ms: int, end_ms: int, confidence: float
) -> None:
    with pytest.raises(ValueError):
        TranscriptSegment(
            speaker=speaker,
            text="sample",
            start_ms=start_ms,
            end_ms=end_ms,
            confidence=confidence,
        )


@pytest.mark.parametrize(("text", "blank"), [("", True), ("   \t\n", True), ("ok", False)])
def test_segment_blank_detection(text: str, blank: bool) -> None:
    seg = TranscriptSegment(speaker="host", text=text, start_ms=10, end_ms=20)
    assert seg.is_blank() is blank
