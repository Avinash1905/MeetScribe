"""Energy- and zero-crossing-based Voice Activity Detector (VAD)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from meetscribe.audio.base import EnergyFrame


@dataclass(frozen=True, slots=True)
class VadConfig:
    """Thresholds and smoothing parameters for energy-based VAD."""

    energy_threshold: float = 0.015
    adaptive_multiplier: float = 2.5
    noise_percentile: float = 0.2
    use_adaptive_threshold: bool = True
    max_zcr: float = 0.45
    min_speech_ms: int = 180
    min_silence_ms: int = 300
    padding_ms: int = 90

    def __post_init__(self) -> None:
        if self.energy_threshold <= 0.0:
            raise ValueError("energy_threshold must be positive")
        if self.adaptive_multiplier < 1.0:
            raise ValueError("adaptive_multiplier must be >= 1.0")
        if not 0.0 <= self.noise_percentile <= 0.5:
            raise ValueError("noise_percentile must be in [0.0, 0.5]")
        if self.min_speech_ms < 0 or self.min_silence_ms < 0 or self.padding_ms < 0:
            raise ValueError("Duration parameters must be non-negative")


@dataclass(frozen=True, slots=True)
class SpeechSpan:
    """Contiguous region classified as containing human speech."""

    start_seconds: float
    end_seconds: float
    mean_rms: float
    peak_rms: float
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        """Duration of the speech span in seconds."""
        return round(self.end_seconds - self.start_seconds, 6)

    def to_dict(self) -> dict[str, float | int]:
        """Serialize span statistics as a dictionary."""
        return {
            "start_seconds": round(self.start_seconds, 4),
            "end_seconds": round(self.end_seconds, 4),
            "duration_seconds": round(self.duration_seconds, 4),
            "mean_rms": round(self.mean_rms, 6),
            "peak_rms": round(self.peak_rms, 6),
            "frame_count": self.frame_count,
        }


def estimate_noise_floor(frames: Sequence[EnergyFrame], *, percentile: float = 0.2) -> float:
    """Estimate background RMS noise floor from the lower energy percentile."""
    if not frames:
        return 0.0
    ordered = sorted(frame.rms for frame in frames)
    idx = min(len(ordered) - 1, max(0, int(len(ordered) * percentile)))
    return ordered[idx]


class VoiceActivityDetector:
    """Classify audio frames into speech/non-speech and emit merged spans."""

    def __init__(self, config: VadConfig | None = None) -> None:
        self.config = config or VadConfig()

    def effective_threshold(self, frames: Sequence[EnergyFrame]) -> float:
        """Compute the RMS threshold combining static floor and adaptive noise estimate."""
        if not self.config.use_adaptive_threshold or not frames:
            return self.config.energy_threshold
        noise = estimate_noise_floor(frames, percentile=self.config.noise_percentile)
        return max(self.config.energy_threshold, noise * self.config.adaptive_multiplier)

    def classify_frames(self, frames: Sequence[EnergyFrame]) -> list[bool]:
        """Return a boolean speech flag for each input :class:`EnergyFrame`."""
        threshold = self.effective_threshold(frames)
        flags: list[bool] = []
        for frame in frames:
            voiced = frame.rms >= threshold and frame.zcr <= self.config.max_zcr
            flags.append(voiced)
        return flags

    def detect_speech(self, frames: Sequence[EnergyFrame]) -> list[SpeechSpan]:
        """Detect speech intervals with silence bridging, short-burst pruning, and padding."""
        if not frames:
            return []
        flags = self.classify_frames(frames)
        total_duration = frames[-1].end_seconds

        # Collect raw contiguous active frame index ranges.
        raw_ranges: list[tuple[int, int]] = []
        start_idx: int | None = None
        for idx, is_speech in enumerate(flags):
            if is_speech and start_idx is None:
                start_idx = idx
            elif not is_speech and start_idx is not None:
                raw_ranges.append((start_idx, idx - 1))
                start_idx = None
        if start_idx is not None:
            raw_ranges.append((start_idx, len(frames) - 1))

        if not raw_ranges:
            return []

        # Bridge short internal silences.
        min_silence_s = self.config.min_silence_ms / 1000.0
        bridged: list[tuple[int, int]] = [raw_ranges[0]]
        for cur_start, cur_end in raw_ranges[1:]:
            prev_start, prev_end = bridged[-1]
            gap = frames[cur_start].start_seconds - frames[prev_end].end_seconds
            if gap <= min_silence_s:
                bridged[-1] = (prev_start, cur_end)
            else:
                bridged.append((cur_start, cur_end))

        # Prune short blips and expand by padding.
        min_speech_s = self.config.min_speech_ms / 1000.0
        pad_s = self.config.padding_ms / 1000.0
        spans: list[SpeechSpan] = []
        for start_i, end_i in bridged:
            raw_start = frames[start_i].start_seconds
            raw_end = frames[end_i].end_seconds
            if (raw_end - raw_start) < min_speech_s:
                continue
            subset = frames[start_i : end_i + 1]
            mean_rms = sum(f.rms for f in subset) / len(subset)
            peak_rms = max(f.rms for f in subset)
            padded_start = max(0.0, raw_start - pad_s)
            padded_end = min(total_duration, raw_end + pad_s)
            if spans and padded_start <= spans[-1].end_seconds:
                prev = spans[-1]
                spans[-1] = SpeechSpan(
                    start_seconds=prev.start_seconds,
                    end_seconds=max(prev.end_seconds, padded_end),
                    mean_rms=(prev.mean_rms * prev.frame_count + mean_rms * len(subset))
                    / (prev.frame_count + len(subset)),
                    peak_rms=max(prev.peak_rms, peak_rms),
                    frame_count=prev.frame_count + len(subset),
                )
            else:
                spans.append(
                    SpeechSpan(
                        start_seconds=padded_start,
                        end_seconds=padded_end,
                        mean_rms=mean_rms,
                        peak_rms=peak_rms,
                        frame_count=len(subset),
                    )
                )
        return spans

    def speech_ratio(self, frames: Sequence[EnergyFrame]) -> float:
        """Compute fraction of total audio duration covered by detected speech."""
        if not frames:
            return 0.0
        total = frames[-1].end_seconds - frames[0].start_seconds
        if total <= 0.0:
            return 0.0
        active = sum(span.duration_seconds for span in self.detect_speech(frames))
        return max(0.0, min(1.0, active / total))
