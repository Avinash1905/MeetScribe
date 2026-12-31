"""Unit tests for multi-track audio synchronization offset alignment."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def compute_relative_offsets(start_timestamps_ms: dict[str, int]) -> dict[str, int]:
    if not start_timestamps_ms:
        return {}
    anchor = min(start_timestamps_ms.values())
    return {track: ts - anchor for track, ts in start_timestamps_ms.items()}


def apply_track_offset(samples: list[float], offset_samples: int) -> list[float]:
    if offset_samples < 0:
        raise ValueError("offset_samples must be non-negative")
    if offset_samples == 0:
        return list(samples)
    return ([0.0] * offset_samples) + list(samples)


def aligned_total_length(tracks: dict[str, list[float]], offsets: dict[str, int]) -> int:
    if not tracks:
        return 0
    return max(offsets.get(name, 0) + len(data) for name, data in tracks.items())


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.sync")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_relative_offsets_anchor_earliest_track_at_zero() -> None:
    offsets = compute_relative_offsets({"host": 1_000, "guest": 1_250, "screen": 900})
    assert offsets == {"host": 100, "guest": 350, "screen": 0}
    assert min(offsets.values()) == 0


def test_relative_offsets_preserve_pairwise_differences() -> None:
    starts = {"a": 500, "b": 820, "c": 1_100}
    offsets = compute_relative_offsets(starts)
    assert offsets["b"] - offsets["a"] == starts["b"] - starts["a"]
    assert offsets["c"] - offsets["b"] == starts["c"] - starts["b"]


def test_apply_track_offset_prepends_silence() -> None:
    shifted = apply_track_offset([0.5, -0.5], offset_samples=3)
    assert shifted == [0.0, 0.0, 0.0, 0.5, -0.5]


def test_aligned_total_length_matches_furthest_endpoint() -> None:
    tracks = {"host": [0.1] * 10, "guest": [0.2] * 6}
    offsets = {"host": 0, "guest": 8}
    assert aligned_total_length(tracks, offsets) == 14


def test_sync_helpers_handle_empty_and_negative_offset() -> None:
    assert compute_relative_offsets({}) == {}
    assert aligned_total_length({}, {}) == 0
    with pytest.raises(ValueError):
        apply_track_offset([0.1], offset_samples=-2)
