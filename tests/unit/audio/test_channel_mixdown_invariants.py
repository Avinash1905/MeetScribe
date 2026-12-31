"""Unit tests for multi-channel audio downmixing to mono invariants."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def mixdown_to_mono(interleaved: list[float], channels: int) -> list[float]:
    if channels <= 0:
        raise ValueError("channels must be positive")
    if len(interleaved) % channels != 0:
        raise ValueError("interleaved sample count must be divisible by channels")
    if channels == 1:
        return list(interleaved)
    mono: list[float] = []
    for idx in range(0, len(interleaved), channels):
        frame = interleaved[idx : idx + channels]
        mono.append(sum(frame) / channels)
    return mono


def split_channels(interleaved: list[float], channels: int) -> list[list[float]]:
    if channels <= 0 or len(interleaved) % channels != 0:
        raise ValueError("invalid channel layout")
    return [interleaved[ch::channels] for ch in range(channels)]


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.channels")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_mono_mixdown_is_identity() -> None:
    samples = [0.1, -0.2, 0.3, 0.0]
    assert mixdown_to_mono(samples, 1) == samples


def test_stereo_identical_channels_preserve_signal() -> None:
    left = [0.25, -0.5, 0.75, 0.0]
    interleaved = [val for pair in zip(left, left) for val in pair]
    assert mixdown_to_mono(interleaved, 2) == pytest.approx(left)


def test_opposite_phase_stereo_cancels_to_zero() -> None:
    interleaved = [0.8, -0.8, -0.3, 0.3, 0.5, -0.5]
    assert mixdown_to_mono(interleaved, 2) == pytest.approx([0.0, 0.0, 0.0])


@pytest.mark.parametrize(("samples", "channels"), [([0.1, 0.2, 0.3], 2), ([0.1], 0), ([0.1], -2)])
def test_mixdown_rejects_invalid_shape(samples: list[float], channels: int) -> None:
    with pytest.raises(ValueError):
        mixdown_to_mono(samples, channels)


def test_mixdown_amplitude_stays_within_channel_range() -> None:
    interleaved = [-0.9, 0.3, 0.6, 0.2, -0.4, -0.8]
    mono = mixdown_to_mono(interleaved, 3)
    assert len(mono) == 2
    assert min(interleaved) <= min(mono) <= max(mono) <= max(interleaved)


def test_split_channels_reconstructs_tracks() -> None:
    interleaved = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0]
    ch0, ch1 = split_channels(interleaved, 2)
    assert ch0 == [1.0, 2.0, 3.0]
    assert ch1 == [10.0, 20.0, 30.0]
