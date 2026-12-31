"""Speaker overlap detection, talk-time ratio, and participation balance analyzer."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from meetscribe.core.models import Meeting, TranscriptSegment
from meetscribe.core.utils import interval_overlap, merge_intervals


@dataclass(frozen=True, slots=True)
class OverlapEvent:
    """Pairwise interval where two different speakers talk simultaneously."""

    speaker_a: str
    speaker_b: str
    start_seconds: float
    end_seconds: float

    @property
    def duration_seconds(self) -> float:
        """Duration of simultaneous speech in seconds."""
        return round(self.end_seconds - self.start_seconds, 6)

    def to_dict(self) -> dict[str, str | float]:
        """Serialize overlap event to a dictionary."""
        return {
            "speaker_a": self.speaker_a,
            "speaker_b": self.speaker_b,
            "start_seconds": round(self.start_seconds, 4),
            "end_seconds": round(self.end_seconds, 4),
            "duration_seconds": round(self.duration_seconds, 4),
        }


@dataclass(frozen=True, slots=True)
class SpeakerTalkStats:
    """Aggregated speaking statistics for a single participant."""

    speaker_id: str
    display_name: str
    talk_seconds: float
    talk_ratio: float
    turn_count: int
    word_count: int
    words_per_minute: float
    longest_turn_seconds: float
    overlap_seconds: float

    def to_dict(self) -> dict[str, str | int | float]:
        """Serialize per-speaker metrics to a dictionary."""
        return {
            "speaker_id": self.speaker_id,
            "display_name": self.display_name,
            "talk_seconds": round(self.talk_seconds, 4),
            "talk_ratio": round(self.talk_ratio, 4),
            "turn_count": self.turn_count,
            "word_count": self.word_count,
            "words_per_minute": round(self.words_per_minute, 2),
            "longest_turn_seconds": round(self.longest_turn_seconds, 4),
            "overlap_seconds": round(self.overlap_seconds, 4),
        }


@dataclass(frozen=True, slots=True)
class TalkTimeReport:
    """Meeting-level speaking time, silence, overlap, and balance summary."""

    meeting_duration_seconds: float
    total_speech_seconds: float
    total_overlap_seconds: float
    silence_seconds: float
    balance_score: float
    speakers: tuple[SpeakerTalkStats, ...]
    overlaps: tuple[OverlapEvent, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize the talk-time report into a dictionary."""
        return {
            "meeting_duration_seconds": round(self.meeting_duration_seconds, 4),
            "total_speech_seconds": round(self.total_speech_seconds, 4),
            "total_overlap_seconds": round(self.total_overlap_seconds, 4),
            "silence_seconds": round(self.silence_seconds, 4),
            "balance_score": round(self.balance_score, 4),
            "speakers": [s.to_dict() for s in self.speakers],
            "overlaps": [o.to_dict() for o in self.overlaps],
        }


def detect_overlaps(
    segments: Sequence[TranscriptSegment],
    *,
    min_overlap_seconds: float = 0.05,
) -> list[OverlapEvent]:
    """Identify overlapping speech regions between distinct speakers."""
    ordered = sorted(segments, key=lambda s: (s.start_seconds, s.end_seconds))
    events: list[OverlapEvent] = []
    for idx, seg_a in enumerate(ordered):
        for seg_b in ordered[idx + 1 :]:
            if seg_b.start_seconds >= seg_a.end_seconds:
                break
            if seg_a.speaker_id == seg_b.speaker_id:
                continue
            ov = interval_overlap(
                seg_a.start_seconds,
                seg_a.end_seconds,
                seg_b.start_seconds,
                seg_b.end_seconds,
            )
            if ov >= min_overlap_seconds:
                start = max(seg_a.start_seconds, seg_b.start_seconds)
                end = min(seg_a.end_seconds, seg_b.end_seconds)
                events.append(
                    OverlapEvent(
                        speaker_a=seg_a.speaker_id,
                        speaker_b=seg_b.speaker_id,
                        start_seconds=start,
                        end_seconds=end,
                    )
                )
    return events


def compute_balance_score(ratios: Sequence[float]) -> float:
    """Compute normalized Shannon entropy in ``[0, 1]`` (1.0 = perfectly even)."""
    positive = [r for r in ratios if r > 0.0]
    if len(positive) <= 1:
        return 0.0 if not positive else 1.0
    total = sum(positive)
    normalized = [r / total for r in positive]
    entropy = -sum(p * math.log(p) for p in normalized)
    return max(0.0, min(1.0, entropy / math.log(len(positive))))


def analyze_segments(
    segments: Sequence[TranscriptSegment],
    *,
    speaker_names: dict[str, str] | None = None,
    min_overlap_seconds: float = 0.05,
) -> TalkTimeReport:
    """Compute comprehensive talk-time and overlap analytics from transcript segments."""
    if not segments:
        return TalkTimeReport(
            meeting_duration_seconds=0.0,
            total_speech_seconds=0.0,
            total_overlap_seconds=0.0,
            silence_seconds=0.0,
            balance_score=0.0,
            speakers=(),
            overlaps=(),
        )

    names = speaker_names or {}
    meeting_start = min(s.start_seconds for s in segments)
    meeting_end = max(s.end_seconds for s in segments)
    meeting_duration = max(0.0, meeting_end - meeting_start)

    merged_all = merge_intervals([(s.start_seconds, s.end_seconds) for s in segments])
    covered_seconds = sum(end - start for start, end in merged_all)
    silence_seconds = max(0.0, meeting_duration - covered_seconds)

    overlaps = detect_overlaps(segments, min_overlap_seconds=min_overlap_seconds)
    overlap_by_speaker: dict[str, float] = defaultdict(float)
    for event in overlaps:
        overlap_by_speaker[event.speaker_a] += event.duration_seconds
        overlap_by_speaker[event.speaker_b] += event.duration_seconds
    total_overlap_seconds = sum(event.duration_seconds for event in overlaps)

    talk_by_speaker: dict[str, float] = defaultdict(float)
    words_by_speaker: dict[str, int] = defaultdict(int)
    turns_by_speaker: dict[str, int] = defaultdict(int)
    longest_by_speaker: dict[str, float] = defaultdict(float)

    for seg in segments:
        dur = seg.duration_seconds
        talk_by_speaker[seg.speaker_id] += dur
        words_by_speaker[seg.speaker_id] += seg.word_count
        turns_by_speaker[seg.speaker_id] += 1
        if dur > longest_by_speaker[seg.speaker_id]:
            longest_by_speaker[seg.speaker_id] = dur

    total_speech = sum(talk_by_speaker.values())
    stats_list: list[SpeakerTalkStats] = []
    for speaker_id, talk_sec in sorted(talk_by_speaker.items(), key=lambda kv: -kv[1]):
        ratio = talk_sec / total_speech if total_speech > 0.0 else 0.0
        wpm = (words_by_speaker[speaker_id] / (talk_sec / 60.0)) if talk_sec > 0.0 else 0.0
        stats_list.append(
            SpeakerTalkStats(
                speaker_id=speaker_id,
                display_name=names.get(speaker_id, speaker_id),
                talk_seconds=talk_sec,
                talk_ratio=ratio,
                turn_count=turns_by_speaker[speaker_id],
                word_count=words_by_speaker[speaker_id],
                words_per_minute=wpm,
                longest_turn_seconds=longest_by_speaker[speaker_id],
                overlap_seconds=overlap_by_speaker[speaker_id],
            )
        )

    balance = compute_balance_score([s.talk_ratio for s in stats_list])
    return TalkTimeReport(
        meeting_duration_seconds=meeting_duration,
        total_speech_seconds=total_speech,
        total_overlap_seconds=total_overlap_seconds,
        silence_seconds=silence_seconds,
        balance_score=balance,
        speakers=tuple(stats_list),
        overlaps=tuple(overlaps),
    )


def analyze_meeting(meeting: Meeting, *, min_overlap_seconds: float = 0.05) -> TalkTimeReport:
    """Run talk-time and overlap analysis on a :class:`Meeting` aggregate."""
    speaker_names = {s.speaker_id: s.display_name for s in meeting.speakers}
    return analyze_segments(
        meeting.segments,
        speaker_names=speaker_names,
        min_overlap_seconds=min_overlap_seconds,
    )
