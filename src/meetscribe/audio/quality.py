"""Audio signal quality metrics including SNR, clipping, dynamic range, and grading."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from meetscribe.audio.base import EnergyFrame
from meetscribe.core.utils import clamp


@dataclass(frozen=True, slots=True)
class AudioQualityReport:
    """Comprehensive acoustic quality evaluation of a recording."""

    snr_db: float
    signal_rms_db: float
    noise_rms_db: float
    peak_db: float
    dynamic_range_db: float
    clipping_ratio: float
    silence_ratio: float
    dc_offset: float
    score: float
    grade: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, float | str | list[str]]:
        """Serialize quality metrics into a JSON-friendly dictionary."""
        return {
            "snr_db": round(self.snr_db, 2),
            "signal_rms_db": round(self.signal_rms_db, 2),
            "noise_rms_db": round(self.noise_rms_db, 2),
            "peak_db": round(self.peak_db, 2),
            "dynamic_range_db": round(self.dynamic_range_db, 2),
            "clipping_ratio": round(self.clipping_ratio, 6),
            "silence_ratio": round(self.silence_ratio, 4),
            "dc_offset": round(self.dc_offset, 6),
            "score": round(self.score, 2),
            "grade": self.grade,
            "warnings": list(self.warnings),
        }


def _to_dbfs(amplitude: float, *, floor_db: float = -96.0) -> float:
    if amplitude <= 0.0:
        return floor_db
    return max(floor_db, 20.0 * math.log10(amplitude))


def _grade_score(score: float) -> str:
    if score >= 85.0:
        return "A"
    if score >= 70.0:
        return "B"
    if score >= 55.0:
        return "C"
    if score >= 40.0:
        return "D"
    return "F"


def estimate_snr_db(frames: Sequence[EnergyFrame]) -> tuple[float, float, float]:
    """Estimate ``(snr_db, signal_rms_db, noise_rms_db)`` from frame RMS percentiles."""
    if not frames:
        return 0.0, -96.0, -96.0
    ordered = sorted(frame.rms for frame in frames)
    n = len(ordered)
    noise_slice = ordered[: max(1, int(n * 0.2))]
    signal_slice = ordered[max(0, int(n * 0.7)) :]
    noise_rms = sum(noise_slice) / len(noise_slice)
    signal_rms = sum(signal_slice) / len(signal_slice)
    signal_db = _to_dbfs(signal_rms)
    noise_db = _to_dbfs(noise_rms)
    snr_db = max(0.0, signal_db - noise_db)
    return snr_db, signal_db, noise_db


def compute_clipping_ratio(samples: Sequence[float], *, threshold: float = 0.99) -> float:
    """Return fraction of samples at or above the clipping threshold."""
    if not samples:
        return 0.0
    clipped = sum(1 for sample in samples if abs(sample) >= threshold)
    return clipped / float(len(samples))


def compute_dc_offset(samples: Sequence[float]) -> float:
    """Return mean amplitude offset from zero."""
    if not samples:
        return 0.0
    return sum(samples) / float(len(samples))


class AudioQualityScorer:
    """Score normalized PCM audio and energy frames for ASR readiness."""

    def __init__(
        self,
        *,
        clipping_threshold: float = 0.99,
        silence_rms_threshold: float = 0.005,
    ) -> None:
        self.clipping_threshold = clipping_threshold
        self.silence_rms_threshold = silence_rms_threshold

    def score(
        self,
        samples: Sequence[float],
        frames: Sequence[EnergyFrame],
    ) -> AudioQualityReport:
        """Analyze samples and frames and return a scored :class:`AudioQualityReport`."""
        if not samples or not frames:
            return AudioQualityReport(
                snr_db=0.0,
                signal_rms_db=-96.0,
                noise_rms_db=-96.0,
                peak_db=-96.0,
                dynamic_range_db=0.0,
                clipping_ratio=0.0,
                silence_ratio=1.0,
                dc_offset=0.0,
                score=0.0,
                grade="F",
                warnings=("Audio recording is empty.",),
            )

        snr_db, signal_db, noise_db = estimate_snr_db(frames)
        peak_amp = max(abs(s) for s in samples)
        peak_db = _to_dbfs(peak_amp)
        clipping_ratio = compute_clipping_ratio(samples, threshold=self.clipping_threshold)
        dc_offset = compute_dc_offset(samples)
        silent_frames = sum(1 for frame in frames if frame.rms < self.silence_rms_threshold)
        silence_ratio = silent_frames / float(len(frames))

        rms_values = [frame.rms for frame in frames]
        dynamic_range_db = max(0.0, _to_dbfs(max(rms_values)) - _to_dbfs(min(rms_values)))

        # Weighted composite score in [0, 100].
        snr_points = clamp((snr_db / 30.0) * 50.0, 0.0, 50.0)
        clip_penalty = clamp(clipping_ratio * 2500.0, 0.0, 25.0)
        level_points = 20.0
        if signal_db < -35.0:
            level_points = clamp(20.0 - (-35.0 - signal_db) * 0.8, 0.0, 20.0)
        elif peak_db > -0.5:
            level_points -= 5.0
        silence_points = 15.0 if 0.05 <= silence_ratio <= 0.6 else 8.0
        dc_penalty = 10.0 if abs(dc_offset) > 0.05 else 0.0
        range_points = clamp((dynamic_range_db / 40.0) * 15.0, 0.0, 15.0)

        total_score = clamp(
            snr_points + level_points + silence_points + range_points - clip_penalty - dc_penalty,
            0.0,
            100.0,
        )

        warnings: list[str] = []
        if snr_db < 12.0:
            warnings.append(f"Low SNR ({snr_db:.1f} dB); background noise may degrade ASR.")
        if clipping_ratio > 0.002:
            warnings.append(f"Audio clipping detected ({clipping_ratio * 100:.2f}% of samples).")
        if signal_db < -35.0:
            warnings.append(f"Recording level is very quiet ({signal_db:.1f} dBFS).")
        if silence_ratio > 0.85:
            warnings.append(f"Recording is mostly silent ({silence_ratio * 100:.1f}%).")
        if abs(dc_offset) > 0.05:
            warnings.append(f"Significant DC offset detected ({dc_offset:.4f}).")

        return AudioQualityReport(
            snr_db=snr_db,
            signal_rms_db=signal_db,
            noise_rms_db=noise_db,
            peak_db=peak_db,
            dynamic_range_db=dynamic_range_db,
            clipping_ratio=clipping_ratio,
            silence_ratio=silence_ratio,
            dc_offset=dc_offset,
            score=total_score,
            grade=_grade_score(total_score),
            warnings=tuple(warnings),
        )
