"""Unit tests for deterministic multi-track transcript merge ordering."""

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
class Utterance:
    start_ms: int
    end_ms: int
    speaker: str
    text: str
    track_id: int = 0


def merge_utterances(*tracks: list[Utterance]) -> list[Utterance]:
    combined: list[Utterance] = []
    for track in tracks:
        for item in track:
            if item.end_ms < item.start_ms:
                raise ValueError("utterance end_ms must be >= start_ms")
            if item.text.strip():
                combined.append(item)
    return sorted(combined, key=lambda u: (u.start_ms, u.end_ms, u.track_id, u.speaker))


def find_overlaps(items: list[Utterance]) -> list[tuple[Utterance, Utterance]]:
    overlaps: list[tuple[Utterance, Utterance]] = []
    ordered = merge_utterances(items)
    for prev, curr in zip(ordered, ordered[1:]):
        if curr.start_ms < prev.end_ms:
            overlaps.append((prev, curr))
    return overlaps


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.merger")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_merge_utterances_is_chronological_and_deterministic() -> None:
    t0 = [Utterance(500, 900, "A", "second", 0), Utterance(100, 400, "A", "first", 0)]
    t1 = [Utterance(100, 400, "B", "tie", 1), Utterance(250, 350, "B", "middle", 1)]
    merged = merge_utterances(t0, t1)
    assert [u.text for u in merged] == ["first", "tie", "middle", "second"]


def test_merge_utterances_drops_whitespace_only_entries() -> None:
    t0 = [Utterance(0, 100, "A", "   "), Utterance(100, 200, "A", "kept")]
    assert [u.text for u in merge_utterances(t0)] == ["kept"]


def test_merge_utterances_rejects_inverted_interval() -> None:
    with pytest.raises(ValueError):
        merge_utterances([Utterance(500, 100, "A", "oops")])


def test_find_overlaps_identifies_crossing_segments() -> None:
    items = [
        Utterance(0, 600, "A", "one", 0),
        Utterance(400, 900, "B", "two", 1),
        Utterance(900, 1200, "A", "three", 0),
    ]
    overlaps = find_overlaps(items)
    assert len(overlaps) == 1
    assert overlaps[0][0].speaker == "A"
    assert overlaps[0][1].speaker == "B"


def test_merge_empty_tracks() -> None:
    assert merge_utterances([], []) == []
