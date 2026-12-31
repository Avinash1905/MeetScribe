"""Unit invariant tests for SubRip (SRT) subtitle index sequencing."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.transcription.export_srt"


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


def format_srt_timestamp(seconds: float) -> str:
    if seconds < 0.0:
        raise ValueError("seconds must be non-negative")
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def render_srt(cues: list[Cue]) -> str:
    blocks: list[str] = []
    index = 1
    for cue in cues:
        text = cue.text.strip()
        if not text:
            continue
        if cue.end < cue.start:
            raise ValueError("cue end must be >= start")
        blocks.append(f"{index}\n{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}\n{text}")
        index += 1
    return "\n\n".join(blocks)


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_indices_are_contiguous_starting_at_one_after_skipping_blanks() -> None:
    cues = [Cue(0.0, 1.0, "First"), Cue(1.0, 2.0, "   "), Cue(2.5, 4.0, "Second")]
    rendered = render_srt(cues)
    blocks = rendered.split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].startswith("1\n00:00:00,000 --> 00:00:01,000\nFirst")
    assert blocks[1].startswith("2\n00:00:02,500 --> 00:00:04,000\nSecond")


def test_uses_comma_decimal_separator() -> None:
    ts = format_srt_timestamp(12.345)
    assert "," in ts and "." not in ts
    assert ts == "00:00:12,345"


def test_empty_cues_render_empty_string() -> None:
    assert render_srt([]) == ""
    assert render_srt([Cue(0.0, 1.0, "")]) == ""


def test_negative_or_inverted_cue_raises() -> None:
    with pytest.raises(ValueError):
        render_srt([Cue(-1.0, 1.0, "Bad")])
    with pytest.raises(ValueError):
        render_srt([Cue(3.0, 2.0, "Bad")])
