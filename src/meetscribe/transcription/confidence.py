"""Transcript confidence scoring, quality grading, and low-confidence flagging."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from statistics import mean, pstdev
from typing import Any, Sequence


class ConfidenceLevel(str, Enum):
    """Discrete quality bucket assigned to words, segments, and transcripts."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    CRITICAL = "critical"


@dataclass(frozen=True)
class WordConfidence:
    """Word token paired with timestamp bounds and ASR confidence score."""

    text: str
    confidence: float
    start: float = 0.0
    end: float = 0.0
    speaker: str | None = None

    @property
    def duration(self) -> float:
        """Return non-negative spoken duration in seconds."""
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class LowConfidenceSpan:
    """Contiguous span of words flagged for human review."""

    segment_index: int
    start_word_index: int
    end_word_index: int
    start_time: float
    end_time: float
    text: str
    mean_confidence: float
    min_confidence: float
    level: ConfidenceLevel
    reason: str


@dataclass(frozen=True)
class SegmentConfidence:
    """Aggregated confidence metrics for a single transcript segment."""

    segment_index: int
    speaker: str | None
    score: float
    min_score: float
    level: ConfidenceLevel
    word_count: int
    flagged_word_count: int
    flagged: bool
    is_outlier: bool = False


@dataclass
class ConfidenceReport:
    """Transcript-wide confidence analytics and review queue."""

    overall_score: float
    overall_level: ConfidenceLevel
    grade: str
    segments: list[SegmentConfidence] = field(default_factory=list)
    low_confidence_spans: list[LowConfidenceSpan] = field(default_factory=list)
    speaker_scores: dict[str, float] = field(default_factory=dict)
    calibration_bins: dict[str, int] = field(default_factory=dict)
    total_words: int = 0
    flagged_words: int = 0

    @property
    def review_ratio(self) -> float:
        """Fraction of total words falling inside low-confidence flags."""
        if self.total_words == 0:
            return 0.0
        return round(self.flagged_words / self.total_words, 4)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this report."""
        return {
            "overall_score": round(self.overall_score, 4),
            "overall_level": self.overall_level.value,
            "grade": self.grade,
            "total_words": self.total_words,
            "flagged_words": self.flagged_words,
            "review_ratio": self.review_ratio,
            "speaker_scores": {k: round(v, 4) for k, v in self.speaker_scores.items()},
            "flagged_span_count": len(self.low_confidence_spans),
            "calibration_bins": dict(self.calibration_bins),
        }


def _clamp_prob(value: float) -> float:
    return min(1.0, max(1e-6, float(value)))


def _grade_from_score(score: float) -> str:
    if score >= 0.92:
        return "A"
    if score >= 0.84:
        return "B"
    if score >= 0.72:
        return "C"
    if score >= 0.60:
        return "D"
    return "F"


class ConfidenceAnalyzer:
    """Evaluate ASR confidence across words and segments and emit review flags."""

    def __init__(
        self,
        *,
        high_threshold: float = 0.85,
        medium_threshold: float = 0.70,
        critical_threshold: float = 0.45,
        aggregation: str = "geometric",
        outlier_z_threshold: float = 1.75,
        max_span_gap_words: int = 1,
    ) -> None:
        if not (0.0 < critical_threshold < medium_threshold < high_threshold <= 1.0):
            raise ValueError("Thresholds must satisfy 0 < critical < medium < high <= 1.")
        if aggregation not in {"arithmetic", "geometric", "harmonic", "duration_weighted"}:
            raise ValueError(f"Unsupported aggregation mode: {aggregation!r}")
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold
        self.critical_threshold = critical_threshold
        self.aggregation = aggregation
        self.outlier_z_threshold = outlier_z_threshold
        self.max_span_gap_words = max(0, max_span_gap_words)

    def classify(self, score: float) -> ConfidenceLevel:
        """Map a continuous confidence score in `[0, 1]` to a discrete level."""
        if score >= self.high_threshold:
            return ConfidenceLevel.HIGH
        if score >= self.medium_threshold:
            return ConfidenceLevel.MEDIUM
        if score >= self.critical_threshold:
            return ConfidenceLevel.LOW
        return ConfidenceLevel.CRITICAL

    def aggregate(self, words: Sequence[WordConfidence]) -> float:
        """Combine word confidences into a single segment score."""
        if not words:
            return 0.0
        probs = [_clamp_prob(w.confidence) for w in words]
        if self.aggregation == "arithmetic":
            return sum(probs) / len(probs)
        if self.aggregation == "geometric":
            return math.exp(sum(math.log(p) for p in probs) / len(probs))
        if self.aggregation == "harmonic":
            return len(probs) / sum(1.0 / p for p in probs)
        weights = [w.duration if w.duration > 0 else 0.1 for w in words]
        total_weight = sum(weights)
        return sum(p * wt for p, wt in zip(probs, weights)) / total_weight

    def _extract_spans(
        self,
        segment_index: int,
        words: Sequence[WordConfidence],
    ) -> list[LowConfidenceSpan]:
        low_indices = [
            idx for idx, w in enumerate(words) if w.confidence < self.medium_threshold
        ]
        if not low_indices:
            return []

        groups: list[list[int]] = [[low_indices[0]]]
        for idx in low_indices[1:]:
            if idx - groups[-1][-1] - 1 <= self.max_span_gap_words:
                groups[-1].append(idx)
            else:
                groups.append([idx])

        spans: list[LowConfidenceSpan] = []
        for group in groups:
            start_i, end_i = group[0], group[-1]
            window = words[start_i : end_i + 1]
            scores = [w.confidence for w in window]
            min_score = min(scores)
            avg_score = mean(scores)
            level = self.classify(min_score)
            reason = "critical_word_confidence" if level == ConfidenceLevel.CRITICAL else "below_review_threshold"
            spans.append(
                LowConfidenceSpan(
                    segment_index=segment_index,
                    start_word_index=start_i,
                    end_word_index=end_i,
                    start_time=window[0].start,
                    end_time=window[-1].end,
                    text=" ".join(w.text for w in window),
                    mean_confidence=round(avg_score, 4),
                    min_confidence=round(min_score, 4),
                    level=level,
                    reason=reason,
                )
            )
        return spans

    def analyze(self, segments: Sequence[Sequence[WordConfidence]]) -> ConfidenceReport:
        """Analyze segmented word confidences and return a complete quality report."""
        all_words = [w for seg in segments for w in seg]
        if not all_words:
            return ConfidenceReport(0.0, ConfidenceLevel.CRITICAL, "F")

        seg_scores = [self.aggregate(seg) for seg in segments if seg]
        avg_seg = mean(seg_scores) if seg_scores else 0.0
        std_seg = pstdev(seg_scores) if len(seg_scores) > 1 else 0.0

        segment_results: list[SegmentConfidence] = []
        spans: list[LowConfidenceSpan] = []
        speaker_buckets: dict[str, list[float]] = {}
        bins = {f"{i / 10:.1f}-{(i + 1) / 10:.1f}": 0 for i in range(10)}
        flagged_words = 0

        for seg_idx, seg in enumerate(segments):
            if not seg:
                continue
            score = self.aggregate(seg)
            min_score = min(w.confidence for w in seg)
            level = self.classify(score)
            seg_flagged = sum(1 for w in seg if w.confidence < self.medium_threshold)
            flagged_words += seg_flagged
            speaker = seg[0].speaker
            is_outlier = std_seg > 1e-6 and (avg_seg - score) / std_seg >= self.outlier_z_threshold

            segment_results.append(
                SegmentConfidence(
                    segment_index=seg_idx,
                    speaker=speaker,
                    score=round(score, 4),
                    min_score=round(min_score, 4),
                    level=level,
                    word_count=len(seg),
                    flagged_word_count=seg_flagged,
                    flagged=level in {ConfidenceLevel.LOW, ConfidenceLevel.CRITICAL} or is_outlier,
                    is_outlier=is_outlier,
                )
            )
            spans.extend(self._extract_spans(seg_idx, seg))

            for word in seg:
                sp = word.speaker or "Unknown"
                speaker_buckets.setdefault(sp, []).append(word.confidence)
                bucket_idx = min(9, max(0, int(word.confidence * 10)))
                key = f"{bucket_idx / 10:.1f}-{(bucket_idx + 1) / 10:.1f}"
                bins[key] += 1

        overall = self.aggregate(all_words)
        speaker_scores = {sp: mean(vals) for sp, vals in sorted(speaker_buckets.items())}

        return ConfidenceReport(
            overall_score=round(overall, 4),
            overall_level=self.classify(overall),
            grade=_grade_from_score(overall),
            segments=segment_results,
            low_confidence_spans=spans,
            speaker_scores=speaker_scores,
            calibration_bins=bins,
            total_words=len(all_words),
            flagged_words=flagged_words,
        )
