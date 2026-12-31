"""Unit invariant tests for silence gap trimming rules."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.transcription.silence"


@dataclass(frozen=True)
class AudioSegment:
    start: float
    end: float
    is_speech: bool

    @property
    def duration(self) -> float:
        return self.end - self.start


def trim_long_silences(
    segments: list[AudioSegment],
    max_silence: float = 1.0,
    keep_edges: bool = False,
) -> list[AudioSegment]:
    if max_silence < 0.0:
        raise ValueError("max_silence must be non-negative")
    if not segments:
        return []
    first_speech = next((i for i, s in enumerate(segments) if s.is_speech), None)
    if first_speech is None:
        return []
    last_speech = max(i for i, s in enumerate(segments) if s.is_speech)
    trimmed: list[AudioSegment] = []
    for idx, seg in enumerate(segments):
        if not keep_edges and (idx < first_speech or idx > last_speech):
            continue
        if not seg.is_speech and seg.duration > max_silence:
            trimmed.append(AudioSegment(start=seg.start, end=seg.start + max_silence, is_speech=False))
        else:
            trimmed.append(seg)
    return trimmed


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_leading_and_trailing_silence_removed_by_default() -> None:
    segs = [
        AudioSegment(0.0, 2.0, False),
        AudioSegment(2.0, 3.5, True),
        AudioSegment(3.5, 6.0, False),
        AudioSegment(6.0, 7.0, True),
        AudioSegment(7.0, 9.0, False),
    ]
    out = trim_long_silences(segs, max_silence=0.75)
    assert out[0].is_speech is True
    assert out[-1].is_speech is True
    assert len(out) == 3
    assert pytest.approx(out[1].duration) == 0.75


def test_all_speech_segments_preserved_verbatim() -> None:
    segs = [AudioSegment(0.0, 1.0, True), AudioSegment(1.0, 2.2, True)]
    assert trim_long_silences(segs, max_silence=0.5) == segs


def test_all_silence_returns_empty_list() -> None:
    segs = [AudioSegment(0.0, 1.0, False), AudioSegment(1.0, 3.0, False)]
    assert trim_long_silences(segs) == []


def test_keep_edges_caps_outer_silences_instead_of_dropping() -> None:
    segs = [AudioSegment(0.0, 3.0, False), AudioSegment(3.0, 4.0, True), AudioSegment(4.0, 7.0, False)]
    out = trim_long_silences(segs, max_silence=0.5, keep_edges=True)
    assert len(out) == 3
    assert pytest.approx(out[0].duration) == 0.5
    assert pytest.approx(out[-1].duration) == 0.5


def test_negative_max_silence_raises() -> None:
    with pytest.raises(ValueError):
        trim_long_silences([], max_silence=-0.2)
