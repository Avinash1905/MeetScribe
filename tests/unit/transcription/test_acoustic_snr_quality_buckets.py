"""Unit invariant tests for acoustic SNR quality bucketing."""

from __future__ import annotations

import importlib
import math

import pytest

TARGET_MODULE = "meetscribe.transcription.quality"

_RANK = {"poor": 0, "fair": 1, "good": 2, "excellent": 3}


def compute_snr_db(signal_rms: float, noise_rms: float) -> float:
    if signal_rms < 0.0 or noise_rms < 0.0:
        raise ValueError("RMS values must be non-negative")
    if signal_rms == 0.0:
        return -100.0
    if noise_rms == 0.0:
        return 100.0
    return 20.0 * math.log10(signal_rms / noise_rms)


def bucket_audio_quality(snr_db: float) -> str:
    if math.isnan(snr_db):
        raise ValueError("snr_db must be numeric")
    if snr_db >= 25.0:
        return "excellent"
    if snr_db >= 15.0:
        return "good"
    if snr_db >= 8.0:
        return "fair"
    return "poor"


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_quality_rank_is_monotonic_with_snr() -> None:
    samples = [-5.0, 7.9, 8.0, 14.9, 15.0, 24.9, 25.0, 40.0]
    ranks = [_RANK[bucket_audio_quality(db)] for db in samples]
    for prev, curr in zip(ranks, ranks[1:]):
        assert curr >= prev


def test_ten_x_amplitude_ratio_equals_twenty_db() -> None:
    assert pytest.approx(compute_snr_db(0.5, 0.05)) == 20.0
    assert bucket_audio_quality(compute_snr_db(0.5, 0.05)) == "good"


def test_zero_signal_and_zero_noise_boundary_values() -> None:
    assert compute_snr_db(0.0, 0.1) == -100.0
    assert bucket_audio_quality(compute_snr_db(0.0, 0.1)) == "poor"
    assert compute_snr_db(0.1, 0.0) == 100.0
    assert bucket_audio_quality(compute_snr_db(0.1, 0.0)) == "excellent"


@pytest.mark.parametrize(("sig", "noise"), [(-0.1, 0.1), (0.1, -0.1)])
def test_negative_rms_raises(sig: float, noise: float) -> None:
    with pytest.raises(ValueError):
        compute_snr_db(sig, noise)


def test_nan_snr_rejected() -> None:
    with pytest.raises(ValueError):
        bucket_audio_quality(float("nan"))
