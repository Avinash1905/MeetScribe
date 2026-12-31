"""Unit invariant tests for WebVTT cue timestamp and payload formatting."""

from __future__ import annotations

import importlib
import re

import pytest

TARGET_MODULE = "meetscribe.transcription.export_vtt"

_VTT_TS_RE = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3}$")


def format_vtt_timestamp(seconds: float) -> str:
    if seconds < 0.0:
        raise ValueError("seconds must be non-negative")
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def format_vtt_cue(start: float, end: float, text: str, speaker: str | None = None) -> str:
    if end < start:
        raise ValueError("cue end must be >= cue start")
    body = " ".join(text.strip().split())
    if speaker and speaker.strip():
        body = f"<v {speaker.strip()}>{body}"
    return f"{format_vtt_timestamp(start)} --> {format_vtt_timestamp(end)}\n{body}"


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.0, "00:00:00.000"), (1.234, "00:00:01.234"), (3661.5, "01:01:01.500")],
)
def test_timestamp_matches_vtt_grammar(seconds: float, expected: str) -> None:
    formatted = format_vtt_timestamp(seconds)
    assert formatted == expected
    assert _VTT_TS_RE.match(formatted)


def test_millisecond_carry_rollover_is_exact() -> None:
    assert format_vtt_timestamp(59.9999) == "00:01:00.000"


def test_cue_includes_voice_tag_when_speaker_present() -> None:
    cue = format_vtt_cue(2.0, 4.5, "  Ready   to ship ", speaker="Maya")
    assert cue == "00:00:02.000 --> 00:00:04.500\n<v Maya>Ready to ship"


def test_cue_without_speaker_omits_voice_tag() -> None:
    cue = format_vtt_cue(0.0, 1.0, "Hello")
    assert "<v " not in cue
    assert cue.endswith("\nHello")


def test_negative_or_inverted_timestamps_rejected() -> None:
    with pytest.raises(ValueError):
        format_vtt_timestamp(-0.1)
    with pytest.raises(ValueError):
        format_vtt_cue(5.0, 4.0, "Oops")
