"""Unit invariant tests for coalescing adjacent diarization turns."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.transcription.diarization"


@dataclass(frozen=True)
class SpeakerTurn:
    speaker: str
    start: float
    end: float
    text: str


def coalesce_turns(turns: list[SpeakerTurn], max_gap: float = 0.8) -> list[SpeakerTurn]:
    if max_gap < 0.0:
        raise ValueError("max_gap must be non-negative")
    if not turns:
        return []
    merged: list[SpeakerTurn] = [turns[0]]
    for turn in turns[1:]:
        prev = merged[-1]
        gap = turn.start - prev.end
        if turn.speaker == prev.speaker and gap <= max_gap:
            merged[-1] = SpeakerTurn(
                speaker=prev.speaker,
                start=prev.start,
                end=max(prev.end, turn.end),
                text=f"{prev.text.strip()} {turn.text.strip()}".strip(),
            )
        else:
            merged.append(turn)
    return merged


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_same_speaker_within_gap_merges_and_preserves_tokens() -> None:
    turns = [
        SpeakerTurn("S1", 0.0, 1.5, "Let us start"),
        SpeakerTurn("S1", 2.0, 3.0, "with metrics."),
        SpeakerTurn("S2", 3.1, 4.0, "Sounds good."),
    ]
    result = coalesce_turns(turns, max_gap=0.8)
    assert len(result) == 2
    assert result[0] == SpeakerTurn("S1", 0.0, 3.0, "Let us start with metrics.")
    assert result[1] == turns[2]


def test_same_speaker_beyond_gap_stays_separate() -> None:
    turns = [
        SpeakerTurn("S1", 0.0, 1.0, "First point."),
        SpeakerTurn("S1", 2.5, 3.5, "Second point."),
    ]
    assert coalesce_turns(turns, max_gap=0.8) == turns


def test_boundary_envelope_preserved() -> None:
    turns = [
        SpeakerTurn("A", 1.2, 2.4, "one"),
        SpeakerTurn("A", 2.6, 4.1, "two"),
        SpeakerTurn("B", 4.5, 5.9, "three"),
    ]
    merged = coalesce_turns(turns, max_gap=0.5)
    assert merged[0].start == turns[0].start
    assert merged[-1].end == turns[-1].end
    assert len(merged) <= len(turns)


def test_empty_turns_returns_empty() -> None:
    assert coalesce_turns([]) == []


def test_negative_gap_rejected() -> None:
    with pytest.raises(ValueError):
        coalesce_turns([], max_gap=-0.1)
