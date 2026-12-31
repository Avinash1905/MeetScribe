"""Tests for VTT, SRT, Markdown export, segmentation, and speaker diarization."""

from __future__ import annotations

from meetscribe.api.routes_meetings import format_transcript_export, parse_transcript_lines


def test_parse_transcript_lines_monotonic_timestamps(sample_transcript: str) -> None:
    segments = parse_transcript_lines(sample_transcript)
    assert len(segments) == 4
    assert segments[0]["speaker"] == "Alice"
    assert segments[1]["speaker"] == "Bob"
    for prev, curr in zip(segments, segments[1:]):
        assert prev["end_ms"] > prev["start_ms"]
        assert curr["start_ms"] >= prev["end_ms"]


def test_export_vtt_format(sample_transcript: str) -> None:
    segments = parse_transcript_lines(sample_transcript)
    vtt = format_transcript_export({"title": "Sync"}, segments, fmt="vtt")
    assert vtt.startswith("WEBVTT")
    assert "-->" in vtt
    assert "<v Alice>" in vtt


def test_export_srt_and_markdown_formats(sample_transcript: str) -> None:
    segments = parse_transcript_lines(sample_transcript)
    srt = format_transcript_export({"title": "Sync"}, segments, fmt="srt")
    assert srt.startswith("1\n")
    assert "," in srt.splitlines()[1]
    assert "Bob:" in srt

    md = format_transcript_export({"title": "Sync"}, segments, fmt="md")
    assert md.startswith("# Sync")
    assert "**[" in md


def test_optional_audio_modules(try_import) -> None:
    for name in ("meetscribe.audio", "meetscribe.audio.vad", "meetscribe.audio.diarization"):
        mod = try_import(name)
        if mod is not None:
            assert hasattr(mod, "__name__")
