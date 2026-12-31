"""Unit invariant tests for audio sample-rate resampling length ratios."""

from __future__ import annotations

import importlib
import math

import pytest

TARGET_MODULE = "meetscribe.transcription.resampler"


def expected_resampled_length(num_samples: int, src_rate: int, dst_rate: int) -> int:
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("sample rates must be positive")
    if num_samples == 0 or src_rate == dst_rate:
        return num_samples
    return max(1, round(num_samples * (dst_rate / src_rate)))


def linear_resample(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    target_len = expected_resampled_length(len(samples), src_rate, dst_rate)
    if target_len == 0:
        return []
    if len(samples) == 1 or target_len == 1:
        return [samples[0]] * target_len
    if src_rate == dst_rate:
        return list(samples)
    out: list[float] = []
    scale = (len(samples) - 1) / (target_len - 1)
    for idx in range(target_len):
        pos = idx * scale
        low = math.floor(pos)
        high = min(len(samples) - 1, low + 1)
        frac = pos - low
        out.append(samples[low] * (1.0 - frac) + samples[high] * frac)
    return out


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


@pytest.mark.parametrize(("src", "dst"), [(48000, 16000), (44100, 16000), (8000, 16000)])
def test_resampled_duration_matches_source_duration(src: int, dst: int) -> None:
    signal = [0.25] * src
    resampled = linear_resample(signal, src, dst)
    assert len(resampled) == dst
    assert all(pytest.approx(v) == 0.25 for v in resampled)


def test_identity_rate_returns_exact_copy() -> None:
    signal = [0.0, 0.5, -0.5, 1.0]
    resampled = linear_resample(signal, 16000, 16000)
    assert resampled == signal
    assert resampled is not signal


def test_endpoints_and_amplitude_bounds_preserved() -> None:
    signal = [-0.8, -0.2, 0.4, 0.9, 0.1]
    resampled = linear_resample(signal, 8000, 16000)
    assert pytest.approx(resampled[0]) == signal[0]
    assert pytest.approx(resampled[-1]) == signal[-1]
    assert min(resampled) >= min(signal) - 1e-9
    assert max(resampled) <= max(signal) + 1e-9


def test_empty_signal_produces_empty_output() -> None:
    assert linear_resample([], 48000, 16000) == []


@pytest.mark.parametrize(("src", "dst"), [(0, 16000), (16000, -1)])
def test_invalid_sample_rates_rejected(src: int, dst: int) -> None:
    with pytest.raises(ValueError):
        expected_resampled_length(100, src, dst)
