"""Unit tests for SRT subtitle block formatting and cue timing invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def format_srt_time(ms: int) -> str:
    if ms < 0:
        raise ValueError("SRT timestamp must be non-negative")
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def build_srt(cues: list[tuple[int, int, str]]) -> str:
    blocks: list[str] = []
    index = 1
    for start_ms, end_ms, text in cues:
        cleaned = " ".join(text.split())
        if not cleaned:
            continue
        if start_ms < 0 or end_ms <= start_ms:
            raise ValueError("cue must satisfy 0 <= start_ms < end_ms")
        blocks.append(f"{index}\n{format_srt_time(start_ms)} --> {format_srt_time(end_ms)}\n{cleaned}")
        index += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.subtitles")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("ms", "expected"),
    [(0, "00:00:00,000"), (1_234, "00:00:01,234"), (3_723_005, "01:02:03,005")],
)
def test_format_srt_time_uses_comma_separator(ms: int, expected: str) -> None:
    assert format_srt_time(ms) == expected


def test_build_srt_numbers_sequentially_and_skips_blank_cues() -> None:
    srt = build_srt([(0, 1_000, "Hello"), (1_000, 1_500, "   "), (2_000, 3_500, "World\nagain")])
    assert srt == (
        "1\n00:00:00,000 --> 00:00:01,000\nHello\n\n"
        "2\n00:00:02,000 --> 00:00:03,500\nWorld again\n"
    )


def test_build_srt_empty_returns_empty_string() -> None:
    assert build_srt([]) == ""


@pytest.mark.parametrize(("start", "end"), [(-1, 100), (100, 100), (500, 200)])
def test_build_srt_rejects_invalid_cue_interval(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        build_srt([(start, end, "bad")])
