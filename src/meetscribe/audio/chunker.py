"""Silence-aware audio splitter and chunk planning for ASR transcription."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from meetscribe.audio.vad import SpeechSpan


@dataclass(frozen=True, slots=True)
class ChunkPlanConfig:
    """Bounds governing how long recordings are partitioned into ASR chunks."""

    max_chunk_seconds: float = 300.0
    min_chunk_seconds: float = 10.0
    target_silence_gap_seconds: float = 0.6
    overlap_seconds: float = 0.5

    def __post_init__(self) -> None:
        if self.max_chunk_seconds <= 0.0:
            raise ValueError("max_chunk_seconds must be positive")
        if self.min_chunk_seconds < 0.0 or self.min_chunk_seconds > self.max_chunk_seconds:
            raise ValueError("min_chunk_seconds must be in [0, max_chunk_seconds]")
        if self.target_silence_gap_seconds < 0.0:
            raise ValueError("target_silence_gap_seconds cannot be negative")
        if self.overlap_seconds < 0.0 or self.overlap_seconds >= self.max_chunk_seconds:
            raise ValueError("overlap_seconds must be >= 0 and < max_chunk_seconds")


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Planned audio chunk interval ready for transcription or slicing."""

    index: int
    start_seconds: float
    end_seconds: float
    split_reason: str
    speech_seconds: float = 0.0

    @property
    def duration_seconds(self) -> float:
        """Total duration of this chunk in seconds."""
        return round(self.end_seconds - self.start_seconds, 6)

    def slice_samples(self, samples: Sequence[float], sample_rate_hz: int) -> list[float]:
        """Extract the PCM sample slice corresponding to this chunk."""
        start_idx = max(0, int(round(self.start_seconds * sample_rate_hz)))
        end_idx = min(len(samples), int(round(self.end_seconds * sample_rate_hz)))
        return list(samples[start_idx:end_idx])

    def to_dict(self) -> dict[str, float | int | str]:
        """Serialize chunk metadata into a dictionary."""
        return {
            "index": self.index,
            "start_seconds": round(self.start_seconds, 4),
            "end_seconds": round(self.end_seconds, 4),
            "duration_seconds": round(self.duration_seconds, 4),
            "speech_seconds": round(self.speech_seconds, 4),
            "split_reason": self.split_reason,
        }


def find_silence_gaps(
    spans: Sequence[SpeechSpan],
    *,
    min_gap_seconds: float = 0.6,
) -> list[tuple[float, float]]:
    """Return silence intervals between consecutive sorted speech spans."""
    if len(spans) < 2:
        return []
    ordered = sorted(spans, key=lambda s: (s.start_seconds, s.end_seconds))
    gaps: list[tuple[float, float]] = []
    for prev, curr in zip(ordered, ordered[1:], strict=False):
        gap = curr.start_seconds - prev.end_seconds
        if gap >= min_gap_seconds:
            gaps.append((prev.end_seconds, curr.start_seconds))
    return gaps


def _overlap_speech(start: float, end: float, spans: Sequence[SpeechSpan]) -> float:
    total = 0.0
    for span in spans:
        ov = min(end, span.end_seconds) - max(start, span.start_seconds)
        if ov > 0.0:
            total += ov
    return total


def _hard_split(
    start: float,
    end: float,
    config: ChunkPlanConfig,
    spans: Sequence[SpeechSpan],
) -> list[tuple[float, float, str]]:
    """Partition an oversized region into fixed chunks with overlap."""
    pieces: list[tuple[float, float, str]] = []
    cursor = start
    step = config.max_chunk_seconds - config.overlap_seconds
    while cursor < end:
        piece_end = min(end, cursor + config.max_chunk_seconds)
        reason = "end" if piece_end >= end else "max_duration_overlap"
        pieces.append((cursor, piece_end, reason))
        if piece_end >= end:
            break
        cursor += step
    return pieces


class ChunkPlanner:
    """Plan bounded transcription chunks prioritizing natural silence boundaries."""

    def __init__(self, config: ChunkPlanConfig | None = None) -> None:
        self.config = config or ChunkPlanConfig()

    def plan(
        self,
        total_duration_seconds: float,
        speech_spans: Sequence[SpeechSpan] = (),
    ) -> list[AudioChunk]:
        """Generate ordered :class:`AudioChunk` ranges covering ``[0, total_duration_seconds]``."""
        if total_duration_seconds <= 0.0:
            return []
        cfg = self.config
        if total_duration_seconds <= cfg.max_chunk_seconds:
            return [
                AudioChunk(
                    index=0,
                    start_seconds=0.0,
                    end_seconds=total_duration_seconds,
                    split_reason="single",
                    speech_seconds=_overlap_speech(0.0, total_duration_seconds, speech_spans),
                )
            ]

        gaps = find_silence_gaps(
            speech_spans,
            min_gap_seconds=cfg.target_silence_gap_seconds,
        )
        midpoints = [0.5 * (g_start + g_end) for g_start, g_end in gaps]

        raw_chunks: list[tuple[float, float, str]] = []
        chunk_start = 0.0

        while chunk_start < total_duration_seconds:
            remaining = total_duration_seconds - chunk_start
            if remaining <= cfg.max_chunk_seconds:
                raw_chunks.append((chunk_start, total_duration_seconds, "end"))
                break

            window_min = chunk_start + cfg.min_chunk_seconds
            window_max = chunk_start + cfg.max_chunk_seconds
            candidates = [pt for pt in midpoints if window_min <= pt <= window_max]

            if candidates:
                split_at = candidates[-1]
                raw_chunks.append((chunk_start, split_at, "silence"))
                chunk_start = split_at
            else:
                hard_end = min(total_duration_seconds, chunk_start + cfg.max_chunk_seconds)
                raw_chunks.append((chunk_start, hard_end, "max_duration_overlap"))
                chunk_start = max(
                    chunk_start + 0.001,
                    hard_end - cfg.overlap_seconds,
                )

        # Normalize any trailing micro-chunk into the previous one if allowed.
        if (
            len(raw_chunks) >= 2
            and (raw_chunks[-1][1] - raw_chunks[-1][0]) < cfg.min_chunk_seconds
            and (raw_chunks[-1][1] - raw_chunks[-2][0]) <= cfg.max_chunk_seconds * 1.1
        ):
            prev_start = raw_chunks[-2][0]
            last_end = raw_chunks[-1][1]
            raw_chunks[-2:] = [(prev_start, last_end, "merged_tail")]

        return [
            AudioChunk(
                index=idx,
                start_seconds=start,
                end_seconds=end,
                split_reason=reason,
                speech_seconds=_overlap_speech(start, end, speech_spans),
            )
            for idx, (start, end, reason) in enumerate(raw_chunks)
        ]

    def plan_uniform(self, total_duration_seconds: float) -> list[AudioChunk]:
        """Plan fixed-width overlapping chunks without silence information."""
        if total_duration_seconds <= 0.0:
            return []
        pieces = _hard_split(0.0, total_duration_seconds, self.config, ())
        return [
            AudioChunk(index=idx, start_seconds=s, end_seconds=e, split_reason=r)
            for idx, (s, e, r) in enumerate(pieces)
        ]
