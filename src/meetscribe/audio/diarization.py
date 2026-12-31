"""Speaker diarization turn smoother and segment merger."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from meetscribe.core.exceptions import DiarizationError
from meetscribe.core.models import TranscriptSegment


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    """Coarse time interval attributed to a single speaker."""

    speaker_id: str
    start_seconds: float
    end_seconds: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.speaker_id.strip():
            raise DiarizationError("SpeakerTurn speaker_id must be non-empty")
        if self.start_seconds < 0.0 or self.end_seconds < self.start_seconds:
            raise DiarizationError(
                f"Invalid turn interval [{self.start_seconds}, {self.end_seconds}]"
            )

    @property
    def duration_seconds(self) -> float:
        """Duration of this turn in seconds."""
        return round(self.end_seconds - self.start_seconds, 6)

    def to_dict(self) -> dict[str, str | float]:
        """Serialize turn fields as a dictionary."""
        return {
            "speaker_id": self.speaker_id,
            "start_seconds": round(self.start_seconds, 4),
            "end_seconds": round(self.end_seconds, 4),
            "duration_seconds": round(self.duration_seconds, 4),
            "confidence": round(self.confidence, 4),
        }


@dataclass(frozen=True, slots=True)
class SmoothingConfig:
    """Parameters controlling diarization turn cleanup and merging."""

    merge_gap_seconds: float = 0.75
    min_turn_seconds: float = 0.4
    absorb_sandwich_seconds: float = 0.8
    join_text_separator: str = " "

    def __post_init__(self) -> None:
        if self.merge_gap_seconds < 0.0:
            raise ValueError("merge_gap_seconds cannot be negative")
        if self.min_turn_seconds < 0.0:
            raise ValueError("min_turn_seconds cannot be negative")
        if self.absorb_sandwich_seconds < 0.0:
            raise ValueError("absorb_sandwich_seconds cannot be negative")


class DiarizationSmoother:
    """Stabilize noisy frame- or segment-level speaker attributions."""

    def __init__(self, config: SmoothingConfig | None = None) -> None:
        self.config = config or SmoothingConfig()

    def smooth_turns(self, turns: Sequence[SpeakerTurn]) -> list[SpeakerTurn]:
        """Apply sandwich absorption, short-turn reassignment, and same-speaker merging."""
        if not turns:
            return []
        ordered = sorted(turns, key=lambda t: (t.start_seconds, t.end_seconds))
        working = list(ordered)

        # Pass 1: absorb brief A-B-A interruptions into A.
        if len(working) >= 3:
            absorbed: list[SpeakerTurn] = [working[0]]
            idx = 1
            while idx < len(working) - 1:
                prev = absorbed[-1]
                curr = working[idx]
                nxt = working[idx + 1]
                if (
                    prev.speaker_id == nxt.speaker_id
                    and curr.speaker_id != prev.speaker_id
                    and curr.duration_seconds <= self.config.absorb_sandwich_seconds
                    and (curr.start_seconds - prev.end_seconds) <= self.config.merge_gap_seconds
                    and (nxt.start_seconds - curr.end_seconds) <= self.config.merge_gap_seconds
                ):
                    avg_conf = (prev.confidence + curr.confidence + nxt.confidence) / 3.0
                    absorbed[-1] = SpeakerTurn(
                        speaker_id=prev.speaker_id,
                        start_seconds=prev.start_seconds,
                        end_seconds=max(prev.end_seconds, nxt.end_seconds),
                        confidence=avg_conf,
                    )
                    idx += 2
                    continue
                absorbed.append(curr)
                idx += 1
            if idx == len(working) - 1:
                absorbed.append(working[-1])
            working = absorbed

        # Pass 2: merge adjacent turns with the same speaker within merge_gap_seconds.
        merged = self._merge_adjacent(working)

        # Pass 3: reassign remaining ultra-short turns to the closer neighbor.
        if len(merged) >= 2 and self.config.min_turn_seconds > 0.0:
            reassigned: list[SpeakerTurn] = []
            for i, turn in enumerate(merged):
                if turn.duration_seconds >= self.config.min_turn_seconds:
                    reassigned.append(turn)
                    continue
                prev_gap = turn.start_seconds - merged[i - 1].end_seconds if i > 0 else float("inf")
                next_gap = (
                    merged[i + 1].start_seconds - turn.end_seconds
                    if i + 1 < len(merged)
                    else float("inf")
                )
                target_speaker = (
                    merged[i - 1].speaker_id if prev_gap <= next_gap else merged[i + 1].speaker_id
                )
                reassigned.append(
                    SpeakerTurn(
                        speaker_id=target_speaker,
                        start_seconds=turn.start_seconds,
                        end_seconds=turn.end_seconds,
                        confidence=turn.confidence,
                    )
                )
            merged = self._merge_adjacent(reassigned)

        return merged

    def _merge_adjacent(self, turns: Sequence[SpeakerTurn]) -> list[SpeakerTurn]:
        if not turns:
            return []
        result: list[SpeakerTurn] = [turns[0]]
        for turn in turns[1:]:
            prev = result[-1]
            gap = turn.start_seconds - prev.end_seconds
            if turn.speaker_id == prev.speaker_id and gap <= self.config.merge_gap_seconds:
                total_dur = max(0.001, prev.duration_seconds + turn.duration_seconds)
                weighted_conf = (
                    prev.confidence * prev.duration_seconds
                    + turn.confidence * turn.duration_seconds
                ) / total_dur
                result[-1] = SpeakerTurn(
                    speaker_id=prev.speaker_id,
                    start_seconds=prev.start_seconds,
                    end_seconds=max(prev.end_seconds, turn.end_seconds),
                    confidence=weighted_conf,
                )
            else:
                result.append(turn)
        return result

    def merge_segments(self, segments: Sequence[TranscriptSegment]) -> list[TranscriptSegment]:
        """Coalesce consecutive transcript segments from the same speaker within the merge gap."""
        if not segments:
            return []
        ordered = sorted(segments, key=lambda s: (s.start_seconds, s.end_seconds))
        merged: list[TranscriptSegment] = [ordered[0]]
        sep = self.config.join_text_separator

        for seg in ordered[1:]:
            prev = merged[-1]
            gap = seg.start_seconds - prev.end_seconds
            if seg.speaker_id == prev.speaker_id and gap <= self.config.merge_gap_seconds:
                joined_text = f"{prev.text.rstrip()}{sep}{seg.text.lstrip()}".strip()
                conf = prev.confidence
                if prev.confidence is not None and seg.confidence is not None:
                    conf = round(0.5 * (prev.confidence + seg.confidence), 4)
                elif seg.confidence is not None:
                    conf = seg.confidence
                merged[-1] = TranscriptSegment(
                    segment_id=prev.segment_id,
                    speaker_id=prev.speaker_id,
                    start_seconds=prev.start_seconds,
                    end_seconds=max(prev.end_seconds, seg.end_seconds),
                    text=joined_text,
                    confidence=conf,
                    language=prev.language,
                    metadata=dict(prev.metadata),
                )
            else:
                merged.append(seg)
        return merged


def assign_speakers_to_segments(
    segments: Sequence[TranscriptSegment],
    turns: Sequence[SpeakerTurn],
) -> list[TranscriptSegment]:
    """Relabel segments using the speaker turn with maximum time overlap."""
    if not turns:
        return list(segments)
    updated: list[TranscriptSegment] = []
    for seg in segments:
        best_speaker = seg.speaker_id
        best_overlap = 0.0
        for turn in turns:
            ov = min(seg.end_seconds, turn.end_seconds) - max(seg.start_seconds, turn.start_seconds)
            if ov > best_overlap:
                best_overlap = ov
                best_speaker = turn.speaker_id
        if best_speaker == seg.speaker_id:
            updated.append(seg)
        else:
            updated.append(
                TranscriptSegment(
                    segment_id=seg.segment_id,
                    speaker_id=best_speaker,
                    start_seconds=seg.start_seconds,
                    end_seconds=seg.end_seconds,
                    text=seg.text,
                    confidence=seg.confidence,
                    language=seg.language,
                    metadata=dict(seg.metadata),
                )
            )
    return updated
