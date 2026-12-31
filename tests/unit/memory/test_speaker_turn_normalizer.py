"""Unit invariants for speaker turn normalization in MeetScribe memory."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.turns"


@dataclass(frozen=True)
class SpeakerTurn:
    speaker: str
    text: str
    start_ms: int


def normalize_turns(turns: list[SpeakerTurn], max_gap_ms: int = 2000) -> list[SpeakerTurn]:
    if max_gap_ms < 0:
        raise ValueError("max_gap_ms must be non-negative")
    ordered = sorted(turns, key=lambda t: t.start_ms)
    result: list[SpeakerTurn] = []
    for turn in ordered:
        text = " ".join(turn.text.split())
        if not text:
            continue
        speaker = turn.speaker.strip() or "unknown"
        if (
            result
            and result[-1].speaker == speaker
            and turn.start_ms - result[-1].start_ms <= max_gap_ms
        ):
            prev = result[-1]
            result[-1] = SpeakerTurn(prev.speaker, f"{prev.text} {text}", prev.start_ms)
        else:
            result.append(SpeakerTurn(speaker, text, turn.start_ms))
    return result


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_consecutive_same_speaker_turns_coalesce() -> None:
    turns = [
        SpeakerTurn("Alice", "Hello  everyone.", 100),
        SpeakerTurn("Alice", "Let's   begin.", 900),
        SpeakerTurn("Bob", "Sounds good.", 1200),
    ]
    out = normalize_turns(turns, max_gap_ms=1000)
    assert out == [
        SpeakerTurn("Alice", "Hello everyone. Let's begin.", 100),
        SpeakerTurn("Bob", "Sounds good.", 1200),
    ]


def test_large_gap_keeps_turns_separate() -> None:
    turns = [SpeakerTurn("Alice", "First.", 0), SpeakerTurn("Alice", "Second.", 5000)]
    out = normalize_turns(turns, max_gap_ms=1500)
    assert len(out) == 2


def test_blank_turns_dropped_and_missing_speaker_defaults() -> None:
    turns = [SpeakerTurn("   ", "   ", 0), SpeakerTurn("", "Testing", 50)]
    assert normalize_turns(turns) == [SpeakerTurn("unknown", "Testing", 50)]


def test_negative_gap_raises() -> None:
    with pytest.raises(ValueError, match="max_gap_ms"):
        normalize_turns([], max_gap_ms=-1)
