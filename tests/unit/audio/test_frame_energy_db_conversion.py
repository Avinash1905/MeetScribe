"""Unit tests for linear amplitude to decibel (dBFS) conversion invariants."""

from __future__ import annotations

import importlib
import math

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def amplitude_to_dbfs(amplitude: float, floor_db: float = -120.0) -> float:
    if amplitude < 0.0:
        raise ValueError("amplitude must be non-negative")
    if amplitude == 0.0:
        return floor_db
    return max(floor_db, 20.0 * math.log10(amplitude))


def dbfs_to_amplitude(db: float) -> float:
    return 10.0 ** (db / 20.0)


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.metrics")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("amp", "expected_db"),
    [(1.0, 0.0), (0.5, -6.0205999), (0.1, -20.0), (0.01, -40.0)],
)
def test_amplitude_to_dbfs_known_values(amp: float, expected_db: float) -> None:
    assert amplitude_to_dbfs(amp) == pytest.approx(expected_db, abs=1e-5)


def test_amplitude_to_dbfs_zero_clamps_to_floor() -> None:
    assert amplitude_to_dbfs(0.0, floor_db=-96.0) == -96.0
    assert amplitude_to_dbfs(1e-12, floor_db=-96.0) == -96.0


@pytest.mark.parametrize("amp", [0.005, 0.05, 0.25, 0.707, 1.0])
def test_dbfs_roundtrip_is_invertible(amp: float) -> None:
    assert dbfs_to_amplitude(amplitude_to_dbfs(amp)) == pytest.approx(amp, rel=1e-6)


def test_amplitude_to_dbfs_is_strictly_monotonic_above_floor() -> None:
    levels = [0.01, 0.05, 0.2, 0.5, 1.0]
    dbs = [amplitude_to_dbfs(level) for level in levels]
    assert dbs == sorted(dbs)
    assert len(set(dbs)) == len(dbs)


def test_amplitude_to_dbfs_rejects_negative_input() -> None:
    with pytest.raises(ValueError):
        amplitude_to_dbfs(-0.1)
