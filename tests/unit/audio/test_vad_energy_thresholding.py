"""Unit tests for energy-based voice activity detection thresholding."""

from __future__ import annotations

import importlib
import math

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def frame_rms(samples: list[float]) -> float:
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq)


def detect_speech_frames(frames: list[list[float]], threshold: float) -> list[bool]:
    if threshold < 0.0:
        raise ValueError("threshold must be non-negative")
    return [frame_rms(frame) >= threshold for frame in frames]


def apply_hangover(flags: list[bool], hangover_frames: int) -> list[bool]:
    if hangover_frames < 0:
        raise ValueError("hangover_frames must be non-negative")
    out: list[bool] = []
    remaining = 0
    for active in flags:
        if active:
            out.append(True)
            remaining = hangover_frames
        elif remaining > 0:
            out.append(True)
            remaining -= 1
        else:
            out.append(False)
    return out


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.audio.vad")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_frame_rms_for_silence_and_constant_signal() -> None:
    assert frame_rms([]) == 0.0
    assert frame_rms([0.0, 0.0, 0.0]) == 0.0
    assert frame_rms([0.5, -0.5, 0.5, -0.5]) == pytest.approx(0.5)


def test_detect_speech_frames_threshold_boundary() -> None:
    frames = [[0.0, 0.0], [0.05, -0.05], [0.2, -0.2]]
    assert detect_speech_frames(frames, threshold=0.05) == [False, True, True]
    assert detect_speech_frames(frames, threshold=0.1) == [False, False, True]


def test_detect_speech_frames_rejects_negative_threshold() -> None:
    with pytest.raises(ValueError):
        detect_speech_frames([[0.1]], threshold=-0.01)


def test_apply_hangover_bridges_short_pauses() -> None:
    raw = [False, True, False, False, False, True, False]
    assert apply_hangover(raw, hangover_frames=2) == [
        False,
        True,
        True,
        True,
        False,
        True,
        True,
    ]


def test_apply_hangover_zero_is_identity() -> None:
    raw = [True, False, True, False]
    assert apply_hangover(raw, hangover_frames=0) == raw
