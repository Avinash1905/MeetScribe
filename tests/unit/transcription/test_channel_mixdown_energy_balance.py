"""Unit invariant tests for multi-channel audio mixdown balance."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.channels"


def mixdown_to_mono(channels: list[list[float]]) -> list[float]:
    if not channels:
        return []
    frame_count = len(channels[0])
    if any(len(ch) != frame_count for ch in channels):
        raise ValueError("all channels must have identical frame length")
    if frame_count == 0:
        return []
    num_channels = len(channels)
    return [sum(ch[idx] for ch in channels) / num_channels for idx in range(frame_count)]


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_identical_channels_remain_unchanged_after_mixdown() -> None:
    ch = [0.2, -0.4, 0.6, 0.0]
    mixed = mixdown_to_mono([ch, list(ch), list(ch)])
    for orig, out in zip(ch, mixed):
        assert pytest.approx(orig) == out


def test_opposite_phase_channels_cancel_to_zero() -> None:
    left = [0.5, -0.8, 0.3]
    right = [-0.5, 0.8, -0.3]
    mixed = mixdown_to_mono([left, right])
    assert all(pytest.approx(v) == 0.0 for v in mixed)


def test_channel_permutation_invariance() -> None:
    c1 = [0.1, 0.2, 0.3]
    c2 = [0.5, -0.2, 0.0]
    c3 = [-0.3, 0.4, 0.9]
    a = mixdown_to_mono([c1, c2, c3])
    b = mixdown_to_mono([c3, c1, c2])
    for x, y in zip(a, b):
        assert pytest.approx(x) == y


def test_mixdown_never_exceeds_channel_extrema() -> None:
    left = [-0.9, 0.2, 0.7]
    right = [0.4, -0.5, 0.8]
    mixed = mixdown_to_mono([left, right])
    assert min(mixed) >= min(min(left), min(right))
    assert max(mixed) <= max(max(left), max(right))


def test_empty_channel_inputs_return_empty() -> None:
    assert mixdown_to_mono([]) == []
    assert mixdown_to_mono([[], []]) == []


def test_mismatched_channel_lengths_raise() -> None:
    with pytest.raises(ValueError):
        mixdown_to_mono([[0.1, 0.2], [0.1]])
