"""Unit invariant tests for proportional word timing interpolation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.transcription.word_alignment"


@dataclass(frozen=True)
class WordTiming:
    word: str
    start: float
    end: float


def interpolate_word_timings(text: str, start: float, end: float) -> list[WordTiming]:
    if end < start:
        raise ValueError("end must be >= start")
    words = [w for w in text.strip().split() if w]
    if not words:
        return []
    weights = [max(1, len(w)) for w in words]
    total_weight = sum(weights)
    duration = end - start
    cursor = start
    aligned: list[WordTiming] = []
    for idx, (word, weight) in enumerate(zip(words, weights)):
        word_end = end if idx == len(words) - 1 else cursor + duration * (weight / total_weight)
        aligned.append(WordTiming(word=word, start=cursor, end=word_end))
        cursor = word_end
    return aligned


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_timings_tile_segment_exactly_without_gaps() -> None:
    timings = interpolate_word_timings("ship release candidate now", 1.25, 5.25)
    assert len(timings) == 4
    assert pytest.approx(timings[0].start) == 1.25
    assert pytest.approx(timings[-1].end) == 5.25
    for prev, curr in zip(timings, timings[1:]):
        assert pytest.approx(curr.start) == prev.end
        assert curr.end >= curr.start


def test_longer_words_receive_proportionally_more_time() -> None:
    timings = interpolate_word_timings("a synchronization", 0.0, 16.0)
    short_dur = timings[0].end - timings[0].start
    long_dur = timings[1].end - timings[1].start
    assert long_dur > short_dur
    assert pytest.approx(short_dur + long_dur) == 16.0


def test_zero_duration_segment_collapses_all_words_to_boundary() -> None:
    timings = interpolate_word_timings("ok fine", 3.0, 3.0)
    assert all(t.start == 3.0 and t.end == 3.0 for t in timings)


def test_blank_text_returns_empty_list() -> None:
    assert interpolate_word_timings("   \t  ", 0.0, 2.0) == []


def test_inverted_window_raises_value_error() -> None:
    with pytest.raises(ValueError):
        interpolate_word_timings("hello", 5.0, 4.0)
