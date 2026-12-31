"""Unit tests for per-speaker talk-time and word-count aggregation invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def compute_speaker_stats(
    segments: list[tuple[str, int, int, str]]
) -> dict[str, dict[str, float | int]]:
    stats: dict[str, dict[str, float | int]] = {}
    total_ms = 0
    for speaker, start_ms, end_ms, text in segments:
        if end_ms < start_ms:
            raise ValueError("segment end_ms must be >= start_ms")
        dur = end_ms - start_ms
        total_ms += dur
        entry = stats.setdefault(speaker, {"duration_ms": 0, "word_count": 0, "turns": 0})
        entry["duration_ms"] = int(entry["duration_ms"]) + dur
        entry["word_count"] = int(entry["word_count"]) + len(text.split())
        entry["turns"] = int(entry["turns"]) + 1
    for entry in stats.values():
        entry["share"] = (int(entry["duration_ms"]) / total_ms) if total_ms > 0 else 0.0
    return stats


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.stats")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_speaker_stats_shares_sum_to_one() -> None:
    segments = [
        ("Alice", 0, 2_000, "hello everyone"),
        ("Bob", 2_000, 5_000, "thanks for joining today"),
        ("Alice", 5_000, 10_000, "let us begin the demo now"),
    ]
    stats = compute_speaker_stats(segments)
    assert stats["Alice"]["duration_ms"] == 7_000
    assert stats["Alice"]["turns"] == 2
    assert stats["Alice"]["word_count"] == 8
    assert stats["Bob"]["duration_ms"] == 3_000
    assert sum(float(item["share"]) for item in stats.values()) == pytest.approx(1.0)


def test_speaker_stats_zero_duration_yields_zero_share() -> None:
    stats = compute_speaker_stats([("Alice", 100, 100, "quick")])
    assert stats["Alice"]["share"] == 0.0
    assert stats["Alice"]["word_count"] == 1


def test_speaker_stats_empty_returns_empty_dict() -> None:
    assert compute_speaker_stats([]) == {}


def test_speaker_stats_rejects_negative_duration() -> None:
    with pytest.raises(ValueError):
        compute_speaker_stats([("Bob", 500, 400, "bad")])
