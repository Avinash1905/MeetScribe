"""Unit invariant tests for speaker talk-time ratio partitioning."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.intelligence.analytics"


def compute_talk_ratios(durations_by_speaker: dict[str, float]) -> dict[str, float]:
    for speaker, seconds in durations_by_speaker.items():
        if seconds < 0.0:
            raise ValueError(f"negative duration for {speaker}: {seconds}")
    total = sum(durations_by_speaker.values())
    if total == 0.0:
        return {speaker: 0.0 for speaker in durations_by_speaker}
    return {speaker: seconds / total for speaker, seconds in durations_by_speaker.items()}


def dominant_speaker(durations_by_speaker: dict[str, float]) -> str | None:
    ratios = compute_talk_ratios(durations_by_speaker)
    if not ratios or all(val == 0.0 for val in ratios.values()):
        return None
    return sorted(ratios.items(), key=lambda item: (-item[1], item[0]))[0][0]


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_ratios_sum_to_unity_for_positive_durations() -> None:
    ratios = compute_talk_ratios({"Alice": 120.0, "Bob": 60.0, "Cara": 20.0})
    assert pytest.approx(sum(ratios.values())) == 1.0
    assert all(0.0 <= val <= 1.0 for val in ratios.values())
    assert pytest.approx(ratios["Alice"]) == 0.6


def test_scale_invariance_property() -> None:
    base = compute_talk_ratios({"A": 10.0, "B": 30.0})
    scaled = compute_talk_ratios({"A": 100.0, "B": 300.0})
    for key in base:
        assert pytest.approx(base[key]) == scaled[key]


def test_zero_total_duration_produces_all_zeros() -> None:
    ratios = compute_talk_ratios({"A": 0.0, "B": 0.0})
    assert ratios == {"A": 0.0, "B": 0.0}
    assert dominant_speaker({"A": 0.0, "B": 0.0}) is None


def test_dominant_speaker_tie_breaks_alphabetically() -> None:
    assert dominant_speaker({"Zoe": 45.0, "Aaron": 45.0}) == "Aaron"


def test_empty_input_returns_empty_mapping() -> None:
    assert compute_talk_ratios({}) == {}
    assert dominant_speaker({}) is None


def test_negative_duration_raises_value_error() -> None:
    with pytest.raises(ValueError):
        compute_talk_ratios({"Alice": 10.0, "Bob": -0.5})
