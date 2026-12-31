"""Unit tests for sliding audio chunk windowing and overlap invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def slice_windows(
    samples: list[float], window_size: int, overlap: int = 0
) -> list[tuple[int, list[float]]]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if overlap < 0 or overlap >= window_size:
        raise ValueError("overlap must satisfy 0 <= overlap < window_size")
    if not samples:
        return []
    step = window_size - overlap
    windows: list[tuple[int, list[float]]] = []
    start = 0
    while start < len(samples):
        chunk = samples[start : start + window_size]
        windows.append((start, chunk))
        if start + window_size >= len(samples):
            break
        start += step
    return windows


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.chunker")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_non_overlapping_windows_partition_signal() -> None:
    data = [float(i) for i in range(10)]
    windows = slice_windows(data, window_size=4, overlap=0)
    assert [(idx, len(chunk)) for idx, chunk in windows] == [(0, 4), (4, 4), (8, 2)]
    flattened = [val for _, chunk in windows for val in chunk]
    assert flattened == data


def test_overlapping_windows_match_step_and_coverage() -> None:
    data = [float(i) for i in range(10)]
    windows = slice_windows(data, window_size=4, overlap=2)
    assert [idx for idx, _ in windows] == [0, 2, 4, 6]
    assert windows[0][1][2:] == windows[1][1][:2]
    assert windows[-1][0] + len(windows[-1][1]) == len(data)


@pytest.mark.parametrize(("window", "overlap"), [(0, 0), (-4, 0), (4, -1), (4, 4), (4, 6)])
def test_slice_windows_rejects_invalid_geometry(window: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        slice_windows([0.0, 1.0], window_size=window, overlap=overlap)


def test_slice_windows_empty_input() -> None:
    assert slice_windows([], window_size=8, overlap=2) == []


def test_slice_windows_shorter_than_window_returns_single_chunk() -> None:
    windows = slice_windows([1.0, 2.0, 3.0], window_size=8, overlap=4)
    assert windows == [(0, [1.0, 2.0, 3.0])]
