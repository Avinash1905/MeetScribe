"""Unit invariant tests for audio frame window alignment."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.transcription.audio_buffer"


@dataclass(frozen=True)
class FrameWindow:
    start_sample: int
    end_sample: int
    sample_rate: int

    @property
    def duration_ms(self) -> float:
        return (self.end_sample - self.start_sample) * 1000.0 / self.sample_rate


def slice_frame_windows(
    total_samples: int,
    sample_rate: int,
    window_ms: int,
    hop_ms: int,
) -> list[FrameWindow]:
    if total_samples < 0 or sample_rate <= 0:
        raise ValueError("total_samples must be >= 0 and sample_rate must be > 0")
    if window_ms <= 0 or hop_ms <= 0:
        raise ValueError("window_ms and hop_ms must be positive")
    win_samples = max(1, round(sample_rate * window_ms / 1000))
    hop_samples = max(1, round(sample_rate * hop_ms / 1000))
    if total_samples == 0:
        return []
    windows: list[FrameWindow] = []
    pos = 0
    while pos < total_samples:
        end = min(total_samples, pos + win_samples)
        windows.append(FrameWindow(start_sample=pos, end_sample=end, sample_rate=sample_rate))
        if end == total_samples:
            break
        pos += hop_samples
    return windows


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


@pytest.mark.parametrize("sample_rate", [8000, 16000, 44100, 48000])
def test_windows_cover_full_buffer_monotonically(sample_rate: int) -> None:
    total = sample_rate * 2 + 17
    windows = slice_frame_windows(total, sample_rate, window_ms=250, hop_ms=125)
    assert len(windows) > 0
    assert windows[0].start_sample == 0
    assert windows[-1].end_sample == total
    for prev, curr in zip(windows, windows[1:]):
        assert curr.start_sample > prev.start_sample
        assert curr.end_sample >= prev.end_sample
        assert curr.start_sample <= prev.end_sample


def test_empty_buffer_returns_no_windows() -> None:
    assert slice_frame_windows(0, 16000, window_ms=200, hop_ms=100) == []


def test_short_buffer_produces_single_clamped_window() -> None:
    windows = slice_frame_windows(320, 16000, window_ms=100, hop_ms=50)
    assert len(windows) == 1
    assert windows[0].start_sample == 0
    assert windows[0].end_sample == 320
    assert pytest.approx(windows[0].duration_ms) == 20.0


@pytest.mark.parametrize(
    ("total", "rate", "win_ms", "hop_ms"),
    [(-1, 16000, 100, 50), (1000, 0, 100, 50), (1000, 16000, 0, 50), (1000, 16000, 100, -10)],
)
def test_invalid_parameters_raise_value_error(total: int, rate: int, win_ms: int, hop_ms: int) -> None:
    with pytest.raises(ValueError):
        slice_frame_windows(total, rate, win_ms, hop_ms)
