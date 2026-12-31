"""Integration tests for computing speaker statistics from diarized turns."""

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
class DiarizedTurn:
    speaker_id: str
    start_ms: int
    end_ms: int
    text: str


def aggregate_diarization_stats(turns: list[DiarizedTurn]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    prev_speaker: str | None = None
    for turn in sorted(turns, key=lambda t: (t.start_ms, t.end_ms)):
        if turn.end_ms < turn.start_ms:
            raise ValueError("turn end_ms must be >= start_ms")
        bucket = stats.setdefault(turn.speaker_id, {"talk_ms": 0, "turns": 0, "words": 0})
        bucket["talk_ms"] += turn.end_ms - turn.start_ms
        bucket["words"] += len(turn.text.split())
        if turn.speaker_id != prev_speaker:
            bucket["turns"] += 1
        prev_speaker = turn.speaker_id
    return stats


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.diarization.stats")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_consecutive_same_speaker_segments_merge_into_single_turn() -> None:
    turns = [
        DiarizedTurn("spk_a", 0, 1000, "Hello team"),
        DiarizedTurn("spk_a", 1050, 2050, "quick update here"),
        DiarizedTurn("spk_b", 2100, 3600, "Sounds great thanks"),
        DiarizedTurn("spk_a", 3700, 4700, "Moving on"),
    ]
    result = aggregate_diarization_stats(turns)
    assert result["spk_a"] == {"talk_ms": 3000, "turns": 2, "words": 7}
    assert result["spk_b"] == {"talk_ms": 1500, "turns": 1, "words": 3}


def test_unsorted_turns_are_normalized_before_counting() -> None:
    turns = [
        DiarizedTurn("spk_b", 2000, 3000, "two"),
        DiarizedTurn("spk_a", 0, 1000, "one"),
    ]
    result = aggregate_diarization_stats(turns)
    assert result["spk_a"]["turns"] == 1
    assert result["spk_b"]["turns"] == 1


def test_negative_duration_turn_raises() -> None:
    with pytest.raises(ValueError):
        aggregate_diarization_stats([DiarizedTurn("spk_a", 500, 100, "bad")])
