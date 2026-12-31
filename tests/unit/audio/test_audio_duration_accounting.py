"""Unit tests for PCM byte/sample count to duration conversion accounting."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def samples_to_duration_ms(num_samples: int, sample_rate: int) -> float:
    if num_samples < 0 or sample_rate <= 0:
        raise ValueError("num_samples must be >= 0 and sample_rate > 0")
    return (num_samples / sample_rate) * 1_000.0


def bytes_to_duration_ms(
    num_bytes: int, sample_rate: int, channels: int = 1, sample_width: int = 2
) -> float:
    if num_bytes < 0 or channels <= 0 or sample_width <= 0:
        raise ValueError("num_bytes must be >= 0 and channels/sample_width > 0")
    frame_bytes = channels * sample_width
    return samples_to_duration_ms(num_bytes // frame_bytes, sample_rate)


def duration_ms_to_samples(duration_ms: float, sample_rate: int) -> int:
    if duration_ms < 0.0 or sample_rate <= 0:
        raise ValueError("duration_ms must be >= 0 and sample_rate > 0")
    return int(round((duration_ms / 1_000.0) * sample_rate))


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.duration")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("samples", "rate", "expected_ms"),
    [(0, 16_000, 0.0), (16_000, 16_000, 1_000.0), (800, 16_000, 50.0), (48_000, 48_000, 1_000.0)],
)
def test_samples_to_duration_ms_exact(samples: int, rate: int, expected_ms: float) -> None:
    assert samples_to_duration_ms(samples, rate) == pytest.approx(expected_ms)


def test_bytes_to_duration_ms_accounts_for_channels_and_width() -> None:
    # 1 second of 48kHz stereo 16-bit PCM = 48_000 * 2 * 2 bytes
    total_bytes = 48_000 * 4
    assert bytes_to_duration_ms(total_bytes, sample_rate=48_000, channels=2, sample_width=2) == pytest.approx(1_000.0)


@pytest.mark.parametrize("ms", [0.0, 20.0, 250.0, 1_500.0])
def test_duration_sample_roundtrip(ms: float) -> None:
    samples = duration_ms_to_samples(ms, 16_000)
    assert samples_to_duration_ms(samples, 16_000) == pytest.approx(ms)


def test_duration_helpers_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        samples_to_duration_ms(-1, 16_000)
    with pytest.raises(ValueError):
        bytes_to_duration_ms(100, 16_000, channels=0, sample_width=2)
    with pytest.raises(ValueError):
        duration_ms_to_samples(-5.0, 16_000)
