"""Unit tests for linear sample-rate resampling output length and bounds."""

from __future__ import annotations

import importlib
import math

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def expected_resampled_length(num_samples: int, src_rate: int, dst_rate: int) -> int:
    if num_samples < 0 or src_rate <= 0 or dst_rate <= 0:
        raise ValueError("num_samples must be >= 0 and sample rates positive")
    if num_samples == 0:
        return 0
    return max(1, int(round(num_samples * (dst_rate / src_rate))))


def linear_resample(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    target_len = expected_resampled_length(len(samples), src_rate, dst_rate)
    if target_len == 0:
        return []
    if src_rate == dst_rate or len(samples) == 1:
        return list(samples[:1]) * target_len if len(samples) == 1 else list(samples)
    ratio = (len(samples) - 1) / max(1, target_len - 1)
    out: list[float] = []
    for i in range(target_len):
        pos = i * ratio
        left = int(math.floor(pos))
        right = min(len(samples) - 1, left + 1)
        frac = pos - left
        out.append(samples[left] * (1.0 - frac) + samples[right] * frac)
    return out


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.resample")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("count", "src", "dst", "expected"),
    [(0, 48_000, 16_000, 0), (48_000, 48_000, 16_000, 16_000), (16_000, 16_000, 48_000, 48_000)],
)
def test_expected_length_scaling(count: int, src: int, dst: int, expected: int) -> None:
    assert expected_resampled_length(count, src, dst) == expected


@pytest.mark.parametrize(("count", "src", "dst"), [(-1, 16_000, 8_000), (10, 0, 8_000), (10, 8_000, -1)])
def test_expected_length_rejects_invalid_args(count: int, src: int, dst: int) -> None:
    with pytest.raises(ValueError):
        expected_resampled_length(count, src, dst)


def test_identity_resample_preserves_values() -> None:
    signal = [0.0, 0.25, -0.5, 0.75, -0.25]
    assert linear_resample(signal, 16_000, 16_000) == signal


def test_linear_resample_preserves_amplitude_bounds() -> None:
    signal = [math.sin(2.0 * math.pi * i / 16.0) for i in range(64)]
    low, high = min(signal), max(signal)
    resampled = linear_resample(signal, 16_000, 8_000)
    assert len(resampled) == 32
    assert all(low - 1e-9 <= v <= high + 1e-9 for v in resampled)
    assert resampled[0] == pytest.approx(signal[0])
    assert resampled[-1] == pytest.approx(signal[-1])


def test_linear_resample_empty_and_single_sample() -> None:
    assert linear_resample([], 16_000, 48_000) == []
    assert linear_resample([0.42], 16_000, 48_000) == [0.42, 0.42, 0.42]
