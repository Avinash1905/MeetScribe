"""Transcript chunk deduplication, overlap trimming, and multi-source merging."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import Iterable, Sequence


_NORM_RE = re.compile(r"[^\w']+", re.UNICODE)


def _norm_tokens(text: str) -> list[str]:
    return [tok for tok in (_NORM_RE.sub("", w).casefold() for w in text.split()) if tok]


@dataclass(frozen=True)
class MergeSegment:
    """Transcript segment participating in deduplication or multi-source merging."""

    speaker: str
    text: str
    start: float
    end: float
    confidence: float = 1.0
    source: str = "default"

    @property
    def duration(self) -> float:
        """Duration of this segment in seconds."""
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class MergeConfig:
    """Thresholds controlling overlap trimming, deduping, and speaker coalescing."""

    overlap_time_tolerance: float = 3.0
    duplicate_similarity_threshold: float = 0.86
    min_overlap_tokens: int = 2
    max_overlap_tokens: int = 30
    coalesce_same_speaker: bool = True
    coalesce_gap_seconds: float = 1.5


@dataclass
class MergeResult:
    """Merged segment list accompanied by deduplication diagnostics."""

    segments: list[MergeSegment] = field(default_factory=list)
    duplicates_removed: int = 0
    overlaps_trimmed: int = 0
    coalesced_count: int = 0


class TranscriptMerger:
    """Deduplicate overlapping audio chunks and merge multi-source transcripts."""

    def __init__(self, config: MergeConfig | None = None) -> None:
        self.config = config or MergeConfig()

    def _find_suffix_prefix_overlap(self, prev_text: str, next_text: str) -> int:
        """Return token count of longest matching suffix of `prev_text` and prefix of `next_text`."""
        prev_norm = _norm_tokens(prev_text)
        next_norm = _norm_tokens(next_text)
        max_k = min(len(prev_norm), len(next_norm), self.config.max_overlap_tokens)
        for k in range(max_k, self.config.min_overlap_tokens - 1, -1):
            if prev_norm[-k:] == next_norm[:k]:
                return k
        return 0

    def _trim_leading_tokens(self, text: str, count: int) -> str:
        """Drop the first `count` alphanumeric-bearing raw tokens while keeping punctuation."""
        raw_tokens = text.split()
        dropped = 0
        idx = 0
        while idx < len(raw_tokens) and dropped < count:
            if _NORM_RE.sub("", raw_tokens[idx]):
                dropped += 1
            idx += 1
        return " ".join(raw_tokens[idx:]).strip()

    def _similarity(self, left: str, right: str) -> float:
        a = " ".join(_norm_tokens(left))
        b = " ".join(_norm_tokens(right))
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return SequenceMatcher(a=a, b=b, autojunk=False).ratio()

    def _prefer_segment(self, first: MergeSegment, second: MergeSegment) -> MergeSegment:
        """Choose the higher-quality segment when two candidates represent the same utterance."""
        if abs(first.confidence - second.confidence) > 0.05:
            return first if first.confidence >= second.confidence else second
        return first if len(first.text.strip()) >= len(second.text.strip()) else second

    def merge(self, segments: Sequence[MergeSegment]) -> MergeResult:
        """Sort, deduplicate, trim boundary overlaps, and optionally coalesce segments."""
        if not segments:
            return MergeResult()

        ordered = sorted(segments, key=lambda s: (s.start, s.end, -s.confidence))
        result: list[MergeSegment] = []
        duplicates_removed = 0
        overlaps_trimmed = 0
        coalesced_count = 0

        for seg in ordered:
            cleaned_text = seg.text.strip()
            if not cleaned_text:
                duplicates_removed += 1
                continue
            current = MergeSegment(
                speaker=seg.speaker,
                text=cleaned_text,
                start=seg.start,
                end=max(seg.start, seg.end),
                confidence=seg.confidence,
                source=seg.source,
            )

            if not result:
                result.append(current)
                continue

            prev = result[-1]
            time_close = current.start <= prev.end + self.config.overlap_time_tolerance
            if time_close:
                sim = self._similarity(prev.text, current.text)
                if sim >= self.config.duplicate_similarity_threshold:
                    result[-1] = self._prefer_segment(prev, current)
                    duplicates_removed += 1
                    continue

                overlap_k = self._find_suffix_prefix_overlap(prev.text, current.text)
                if overlap_k > 0:
                    trimmed = self._trim_leading_tokens(current.text, overlap_k)
                    overlaps_trimmed += 1
                    if not trimmed:
                        duplicates_removed += 1
                        continue
                    current = MergeSegment(
                        speaker=current.speaker,
                        text=trimmed,
                        start=max(current.start, prev.end),
                        end=max(current.end, max(current.start, prev.end)),
                        confidence=current.confidence,
                        source=current.source,
                    )

            if (
                self.config.coalesce_same_speaker
                and current.speaker == prev.speaker
                and current.start - prev.end <= self.config.coalesce_gap_seconds
            ):
                total_dur = prev.duration + current.duration
                if total_dur > 0:
                    conf = (prev.confidence * prev.duration + current.confidence * current.duration) / total_dur
                else:
                    conf = (prev.confidence + current.confidence) * 0.5
                result[-1] = MergeSegment(
                    speaker=prev.speaker,
                    text=f"{prev.text} {current.text}".strip(),
                    start=prev.start,
                    end=max(prev.end, current.end),
                    confidence=round(conf, 4),
                    source=prev.source if prev.source == current.source else "merged",
                )
                coalesced_count += 1
            else:
                result.append(current)

        return MergeResult(
            segments=result,
            duplicates_removed=duplicates_removed,
            overlaps_trimmed=overlaps_trimmed,
            coalesced_count=coalesced_count,
        )

    def merge_chunks(self, chunks: Iterable[Sequence[MergeSegment]]) -> MergeResult:
        """Flatten chunked transcription outputs and produce a single clean timeline."""
        combined: list[MergeSegment] = []
        for chunk in chunks:
            combined.extend(chunk)
        return self.merge(combined)

    def merge_sources(
        self,
        primary: Sequence[MergeSegment],
        secondary: Sequence[MergeSegment],
    ) -> MergeResult:
        """Merge a primary transcript with a secondary fallback source."""
        tagged_primary = [
            MergeSegment(s.speaker, s.text, s.start, s.end, s.confidence, source="primary")
            for s in primary
        ]
        tagged_secondary = [
            MergeSegment(s.speaker, s.text, s.start, s.end, s.confidence, source="secondary")
            for s in secondary
        ]
        return self.merge([*tagged_primary, *tagged_secondary])
