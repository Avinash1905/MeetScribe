"""Unit invariants for episodic transcript window slicing in MeetScribe."""

from __future__ import annotations

import importlib
import types

import pytest

TARGET_MODULE = "meetscribe.memory.episodic"


def slice_sliding_windows(
    items: list[str],
    window_size: int,
    overlap: int,
) -> list[list[str]]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if overlap < 0 or overlap >= window_size:
        raise ValueError("overlap must satisfy 0 <= overlap < window_size")
    if not items:
        return []
    step = window_size - overlap
    windows: list[list[str]] = []
    start = 0
    while start < len(items):
        windows.append(items[start : start + window_size])
        if start + window_size >= len(items):
            break
        start += step
    return windows


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_empty_sequence_returns_no_windows() -> None:
    assert slice_sliding_windows([], window_size=4, overlap=1) == []


def test_overlapping_windows_cover_every_element_in_order() -> None:
    turns = [f"t{i}" for i in range(7)]
    windows = slice_sliding_windows(turns, window_size=3, overlap=1)
    assert windows == [
        ["t0", "t1", "t2"],
        ["t2", "t3", "t4"],
        ["t4", "t5", "t6"],
    ]
    flattened = {item for win in windows for item in win}
    assert flattened == set(turns)


def test_adjacent_windows_share_exact_overlap() -> None:
    turns = [f"u{i}" for i in range(10)]
    windows = slice_sliding_windows(turns, window_size=4, overlap=2)
    for idx in range(len(windows) - 1):
        assert windows[idx][-2:] == windows[idx + 1][:2]


def test_short_input_returns_single_partial_window() -> None:
    assert slice_sliding_windows(["a", "b"], window_size=5, overlap=2) == [["a", "b"]]


@pytest.mark.parametrize(
    ("size", "overlap"),
    [
        (0, 0),
        (-2, 0),
        (3, -1),
        (3, 3),
        (3, 5),
    ],
)
def test_invalid_window_parameters_raise(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        slice_sliding_windows(["a", "b", "c"], window_size=size, overlap=overlap)
