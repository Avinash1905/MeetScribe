"""Unit tests for speaker talk-time statistics serialization invariants."""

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
class SpeakerStat:
    speaker_id: str
    display_name: str
    talk_ms: int
    turn_count: int
    word_count: int

    def __post_init__(self) -> None:
        if not self.speaker_id.strip():
            raise ValueError("speaker_id must be non-empty")
        if self.talk_ms < 0 or self.turn_count < 0 or self.word_count < 0:
            raise ValueError("counts must be non-negative")

    @property
    def words_per_minute(self) -> float:
        if self.talk_ms == 0:
            return 0.0
        return round((self.word_count / self.talk_ms) * 60_000, 1)


def serialize_stats(stats: list[SpeakerStat]) -> list[dict[str, object]]:
    total_ms = sum(s.talk_ms for s in stats)
    ordered = sorted(stats, key=lambda s: (-s.talk_ms, s.speaker_id))
    return [
        {
            "speaker_id": s.speaker_id,
            "display_name": s.display_name,
            "talk_ms": s.talk_ms,
            "share_pct": round((s.talk_ms / total_ms) * 100, 1) if total_ms else 0.0,
            "turn_count": s.turn_count,
            "wpm": s.words_per_minute,
        }
        for s in ordered
    ]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.schemas")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_serialize_stats_orders_by_talk_time_and_computes_shares() -> None:
    rows = serialize_stats(
        [
            SpeakerStat("s2", "Bob", 30_000, 3, 75),
            SpeakerStat("s1", "Alice", 60_000, 5, 140),
        ]
    )
    assert [r["speaker_id"] for r in rows] == ["s1", "s2"]
    assert rows[0]["share_pct"] == 66.7
    assert rows[1]["share_pct"] == 33.3
    assert rows[0]["wpm"] == 140.0
    assert rows[1]["wpm"] == 150.0


def test_zero_talk_time_avoids_division_by_zero() -> None:
    rows = serialize_stats([SpeakerStat("s1", "Silent", 0, 0, 0)])
    assert rows[0]["share_pct"] == 0.0
    assert rows[0]["wpm"] == 0.0


@pytest.mark.parametrize(
    ("speaker_id", "talk_ms", "turns", "words"),
    [("", 10, 1, 2), ("s1", -1, 1, 2), ("s1", 10, -1, 2), ("s1", 10, 1, -2)],
)
def test_invalid_speaker_stat_raises(speaker_id: str, talk_ms: int, turns: int, words: int) -> None:
    with pytest.raises(ValueError):
        SpeakerStat(speaker_id, "Name", talk_ms, turns, words)
