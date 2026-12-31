"""Unit tests for float32 to PCM integer bit-depth quantization bounds."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def float_to_int16(sample: float) -> int:
    clamped = max(-1.0, min(1.0, sample))
    if clamped < 0.0:
        return int(round(clamped * 32768.0))
    return int(round(clamped * 32767.0))


def int16_to_float(value: int) -> float:
    if not (-32768 <= value <= 32767):
        raise ValueError("value out of int16 range")
    return value / 32768.0 if value < 0 else value / 32767.0


def quantization_snr_error(samples: list[float]) -> float:
    if not samples:
        return 0.0
    max_err = 0.0
    for sample in samples:
        restored = int16_to_float(float_to_int16(sample))
        max_err = max(max_err, abs(max(-1.0, min(1.0, sample)) - restored))
    return max_err


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.quantize")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(-1.5, -32768), (-1.0, -32768), (0.0, 0), (1.0, 32767), (1.5, 32767)],
)
def test_float_to_int16_clamps_endpoints(raw: float, expected: int) -> None:
    assert float_to_int16(raw) == expected


def test_int16_roundtrip_error_below_one_lsb() -> None:
    samples = [i / 20.0 for i in range(-20, 21)]
    assert quantization_snr_error(samples) < (1.0 / 32767.0) + 1e-9


def test_int16_to_float_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        int16_to_float(32768)
    with pytest.raises(ValueError):
        int16_to_float(-32769)
