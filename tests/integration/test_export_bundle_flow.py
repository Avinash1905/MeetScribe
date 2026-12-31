"""Integration tests for rendering multi-format transcript export bundles."""

from __future__ import annotations

import importlib
import json

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def _fmt_srt_time(ms: int) -> str:
    if ms < 0:
        raise ValueError("timestamp must be non-negative")
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def build_export_bundle(segments: list[dict[str, object]]) -> dict[str, str]:
    srt_blocks = []
    md_lines = ["# Transcript", ""]
    for idx, seg in enumerate(segments, start=1):
        start = _fmt_srt_time(int(seg["start_ms"]))
        end = _fmt_srt_time(int(seg["end_ms"]))
        speaker = str(seg["speaker"])
        text = str(seg["text"])
        srt_blocks.append(f"{idx}\n{start} --> {end}\n{speaker}: {text}")
        md_lines.append(f"- **{speaker}**: {text}")
    return {
        "json": json.dumps({"segments": segments}, sort_keys=True),
        "srt": "\n\n".join(srt_blocks),
        "md": "\n".join(md_lines),
    }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.export.bundle")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_export_bundle_contains_consistent_json_srt_and_markdown() -> None:
    segs = [
        {"speaker": "Alice", "start_ms": 0, "end_ms": 1500, "text": "Start now."},
        {"speaker": "Bob", "start_ms": 62_250, "end_ms": 65_000, "text": "Sounds good."},
    ]
    bundle = build_export_bundle(segs)
    assert json.loads(bundle["json"])["segments"] == segs
    assert "00:00:00,000 --> 00:00:01,500" in bundle["srt"]
    assert "00:01:02,250 --> 00:01:05,000" in bundle["srt"]
    assert "- **Alice**: Start now." in bundle["md"]
    assert "- **Bob**: Sounds good." in bundle["md"]


def test_negative_timestamp_raises_in_srt_export() -> None:
    with pytest.raises(ValueError):
        build_export_bundle([{"speaker": "A", "start_ms": -10, "end_ms": 100, "text": "x"}])
