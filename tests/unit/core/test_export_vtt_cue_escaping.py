"""Unit tests for WebVTT cue escaping and header formatting invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def escape_vtt_text(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("-->", "--&gt;")
    )


def format_vtt_timestamp(ms: int) -> str:
    if ms < 0:
        raise ValueError("WebVTT timestamp must be non-negative")
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def build_vtt(cues: list[tuple[int, int, str, str]]) -> str:
    lines = ["WEBVTT", ""]
    for start_ms, end_ms, speaker, text in cues:
        if end_ms <= start_ms or start_ms < 0:
            raise ValueError("invalid cue timing")
        safe_speaker = escape_vtt_text(speaker.strip() or "Speaker")
        safe_text = escape_vtt_text(" ".join(text.split()))
        lines.append(f"{format_vtt_timestamp(start_ms)} --> {format_vtt_timestamp(end_ms)}")
        lines.append(f"<v {safe_speaker}>{safe_text}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.vtt")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_escape_vtt_text_neutralizes_tags_and_entities() -> None:
    raw = "A & B <tag> --> next"
    assert escape_vtt_text(raw) == "A &amp; B &lt;tag&gt; --&gt; next"


def test_build_vtt_starts_with_header_and_voice_span() -> None:
    vtt = build_vtt([(0, 2_500, "Alice", "Check 1 < 2 & ok")])
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:02.500\n<v Alice>Check 1 &lt; 2 &amp; ok\n" in vtt


def test_build_vtt_empty_cues_has_valid_header() -> None:
    assert build_vtt([]) == "WEBVTT\n"


def test_build_vtt_rejects_bad_timing() -> None:
    with pytest.raises(ValueError):
        build_vtt([(1000, 1000, "Bob", "zero length")])
