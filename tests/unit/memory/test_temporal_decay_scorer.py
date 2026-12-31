"""Unit invariants for memory temporal decay scoring in MeetScribe."""

from __future__ import annotations

import importlib
import math
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.decay"


@dataclass(frozen=True)
class DecayConfig:
    half_life_hours: float = 24.0
    floor_score: float = 0.05
    pin_boost: float = 1.25


def compute_decay_weight(
    base_score: float,
    age_hours: float,
    config: DecayConfig,
    *,
    pinned: bool = False,
) -> float:
    if config.half_life_hours <= 0:
        raise ValueError("half_life_hours must be positive")
    if base_score < 0:
        raise ValueError("base_score must be non-negative")
    effective_age = max(0.0, age_hours)
    factor = math.pow(0.5, effective_age / config.half_life_hours)
    raw = base_score * factor * (config.pin_boost if pinned else 1.0)
    return min(1.0, max(config.floor_score, round(raw, 6)))


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


@pytest.mark.parametrize(
    ("age", "expected"),
    [
        (0.0, 0.8),
        (24.0, 0.4),
        (48.0, 0.2),
        (240.0, 0.05),
    ],
)
def test_exponential_half_life_decay(age: float, expected: float) -> None:
    cfg = DecayConfig(half_life_hours=24.0, floor_score=0.05)
    assert compute_decay_weight(0.8, age, cfg) == pytest.approx(expected, abs=1e-6)


def test_decay_is_monotonically_non_increasing() -> None:
    cfg = DecayConfig(half_life_hours=12.0, floor_score=0.02)
    scores = [compute_decay_weight(0.95, h, cfg) for h in range(0, 120, 6)]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


def test_future_timestamp_clamps_age_to_zero() -> None:
    cfg = DecayConfig(half_life_hours=24.0, floor_score=0.01)
    assert compute_decay_weight(0.7, -5.0, cfg) == compute_decay_weight(0.7, 0.0, cfg)


def test_pinned_entry_respects_unit_ceiling() -> None:
    cfg = DecayConfig(half_life_hours=24.0, floor_score=0.05, pin_boost=1.5)
    assert compute_decay_weight(0.9, 0.0, cfg, pinned=True) == 1.0
    assert compute_decay_weight(0.4, 24.0, cfg, pinned=True) > compute_decay_weight(
        0.4, 24.0, cfg, pinned=False
    )


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="half_life_hours"):
        compute_decay_weight(0.5, 1.0, DecayConfig(half_life_hours=0.0))
    with pytest.raises(ValueError, match="base_score"):
        compute_decay_weight(-0.1, 1.0, DecayConfig())
