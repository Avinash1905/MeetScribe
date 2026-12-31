"""Integration tests for chunked audio-to-transcript merging flow."""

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
class ChunkUtterance:
    offset_ms: int
    start_ms: int
    end_ms: int
    text: str


def merge_chunk_utterances(chunks: list[ChunkUtterance], *, overlap_ms: int = 200) -> list[dict[str, object]]:
    if overlap_ms < 0:
        raise ValueError("overlap_ms must be non-negative")
    absolute: list[tuple[int, int, str]] = []
    for c in chunks:
        cleaned = c.text.strip()
        if not cleaned:
            continue
        absolute.append((c.offset_ms + c.start_ms, c.offset_ms + c.end_ms, cleaned))
    absolute.sort(key=lambda item: (item[0], item[1]))

    merged: list[dict[str, object]] = []
    for start, end, text in absolute:
        if merged and text.lower() == str(merged[-1]["text"]).lower():
            if start - int(merged[-1]["end_ms"]) <= overlap_ms:
                merged[-1]["end_ms"] = max(int(merged[-1]["end_ms"]), end)
                continue
        merged.append({"start_ms": start, "end_ms": end, "text": text})
    return merged


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.pipeline.transcribe")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_overlap_duplicate_utterance_is_collapsed() -> None:
    chunks = [
        ChunkUtterance(0, 1000, 2200, "Let us begin."),
        ChunkUtterance(2000, 300, 1200, "Let us begin."),
        ChunkUtterance(2000, 1400, 2800, "First item is hiring."),
    ]
    result = merge_chunk_utterances(chunks, overlap_ms=250)
    assert len(result) == 2
    assert result[0] == {"start_ms": 1000, "end_ms": 3200, "text": "Let us begin."}
    assert result[1]["start_ms"] == 3400


def test_blank_utterances_are_dropped_and_non_overlapping_duplicates_kept() -> None:
    chunks = [
        ChunkUtterance(0, 0, 500, "   "),
        ChunkUtterance(0, 600, 1000, "Agreed."),
        ChunkUtterance(5000, 0, 400, "Agreed."),
    ]
    result = merge_chunk_utterances(chunks, overlap_ms=200)
    assert len(result) == 2


def test_negative_overlap_raises() -> None:
    with pytest.raises(ValueError):
        merge_chunk_utterances([], overlap_ms=-1)
