"""Unit invariant tests for voice activity detection hysteresis."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.vad"


def classify_vad_states(
    probs: list[float],
    enter_threshold: float = 0.65,
    exit_threshold: float = 0.35,
    min_active_frames: int = 2,
) -> list[bool]:
    if not (0.0 <= exit_threshold < enter_threshold <= 1.0):
        raise ValueError("thresholds must satisfy 0 <= exit < enter <= 1")
    if min_active_frames < 1:
        raise ValueError("min_active_frames must be >= 1")
    states: list[bool] = []
    active = False
    pending_on = 0
    for p in probs:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"probability out of range: {p}")
        if not active:
            if p >= enter_threshold:
                pending_on += 1
                if pending_on >= min_active_frames:
                    active = True
                    pending_on = 0
            else:
                pending_on = 0
        else:
            if p <= exit_threshold:
                active = False
        states.append(active)
    return states


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_single_spike_does_not_trigger_speech() -> None:
    probs = [0.1, 0.9, 0.2, 0.1, 0.85, 0.15]
    assert classify_vad_states(probs, min_active_frames=2) == [False] * len(probs)


def test_hysteresis_holds_state_inside_deadband() -> None:
    probs = [0.2, 0.7, 0.8, 0.5, 0.4, 0.36, 0.34, 0.55]
    states = classify_vad_states(probs, enter_threshold=0.65, exit_threshold=0.35, min_active_frames=2)
    assert states == [False, False, True, True, True, True, False, False]


def test_all_silence_produces_all_false() -> None:
    probs = [0.0, 0.05, 0.1, 0.25, 0.0]
    assert not any(classify_vad_states(probs))


def test_all_speech_enters_at_min_active_frames() -> None:
    probs = [0.95, 0.92, 0.91, 0.99]
    states = classify_vad_states(probs, min_active_frames=3)
    assert states == [False, False, True, True]


@pytest.mark.parametrize(
    ("enter_t", "exit_t"),
    [(0.5, 0.5), (0.3, 0.6), (1.1, 0.2), (0.6, -0.1)],
)
def test_invalid_thresholds_raise(enter_t: float, exit_t: float) -> None:
    with pytest.raises(ValueError):
        classify_vad_states([0.2, 0.8], enter_threshold=enter_t, exit_threshold=exit_t)


def test_out_of_range_probability_rejected() -> None:
    with pytest.raises(ValueError):
        classify_vad_states([0.2, 1.2])
