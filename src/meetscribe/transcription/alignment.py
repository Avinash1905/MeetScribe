"""Word-level timestamp alignment, repair, and interpolation utilities."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import Sequence


_TOKEN_RE = re.compile(r"\S+")
_ALPHA_RE = re.compile(r"[^\w']+", re.UNICODE)
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


def _norm_token(word: str) -> str:
    return _ALPHA_RE.sub("", word).casefold()


def _estimate_weight(word: str) -> float:
    """Estimate spoken duration weight using syllable count and character length."""
    cleaned = _norm_token(word)
    if not cleaned:
        return 0.4
    syllables = len(_VOWEL_GROUP_RE.findall(cleaned))
    if cleaned.endswith("e") and syllables > 1:
        syllables -= 1
    syllable_score = max(1, syllables)
    length_bonus = min(len(cleaned), 12) * 0.12
    pause_bonus = 0.35 if word.endswith((".", "?", "!")) else (0.18 if word.endswith((",", ";", ":")) else 0.0)
    return syllable_score + length_bonus + pause_bonus


@dataclass(frozen=True)
class TimedWord:
    """Single transcript token anchored to start and end times in seconds."""

    text: str
    start: float
    end: float
    confidence: float = 1.0
    interpolated: bool = False

    @property
    def duration(self) -> float:
        """Return non-negative duration of the word in seconds."""
        return max(0.0, self.end - self.start)

    def midpoint(self) -> float:
        """Return the midpoint timestamp of the word."""
        return self.start + self.duration * 0.5


@dataclass
class AlignedSegment:
    """Segment containing ordered, timestamp-aligned words."""

    start: float
    end: float
    words: list[TimedWord] = field(default_factory=list)
    speaker: str | None = None

    @property
    def text(self) -> str:
        """Join word tokens into readable segment text."""
        return " ".join(word.text for word in self.words)

    def words_in_range(self, start: float, end: float) -> list[TimedWord]:
        """Return words whose intervals intersect `[start, end]`."""
        return [w for w in self.words if w.end >= start and w.start <= end]


@dataclass(frozen=True)
class AlignmentReport:
    """Diagnostics produced when repairing or aligning timed words."""

    aligned_words: list[TimedWord]
    overlaps_fixed: int
    interpolated_count: int
    unmatched_reference_tokens: int
    matched_ratio: float


class WordAligner:
    """Align transcript text tokens to timed words and enforce timestamp invariants."""

    def __init__(
        self,
        *,
        min_word_duration: float = 0.04,
        max_word_duration: float = 4.0,
        overlap_strategy: str = "split",
    ) -> None:
        if min_word_duration <= 0:
            raise ValueError("min_word_duration must be positive.")
        if max_word_duration < min_word_duration:
            raise ValueError("max_word_duration must be >= min_word_duration.")
        if overlap_strategy not in {"split", "clamp_prev", "clamp_next"}:
            raise ValueError(f"Unsupported overlap_strategy: {overlap_strategy!r}")
        self.min_word_duration = min_word_duration
        self.max_word_duration = max_word_duration
        self.overlap_strategy = overlap_strategy

    def distribute_segment(
        self,
        text: str,
        start: float,
        end: float,
        *,
        default_confidence: float = 0.75,
        interpolated: bool = True,
    ) -> list[TimedWord]:
        """Distribute a segment time span across tokens using spoken-duration weights."""
        tokens = _TOKEN_RE.findall(text)
        if not tokens:
            return []
        safe_start = max(0.0, start)
        safe_end = max(safe_start + self.min_word_duration * len(tokens), end)
        span = safe_end - safe_start

        weights = [_estimate_weight(token) for token in tokens]
        total_weight = sum(weights) or float(len(tokens))
        cursor = safe_start
        result: list[TimedWord] = []

        for idx, (token, weight) in enumerate(zip(tokens, weights)):
            if idx == len(tokens) - 1:
                word_end = safe_end
            else:
                duration = max(self.min_word_duration, span * (weight / total_weight))
                word_end = min(safe_end, cursor + duration)
            result.append(
                TimedWord(
                    text=token,
                    start=round(cursor, 4),
                    end=round(max(cursor + 0.001, word_end), 4),
                    confidence=default_confidence,
                    interpolated=interpolated,
                )
            )
            cursor = word_end
        return self.repair_timestamps(result)[0]

    def repair_timestamps(self, words: Sequence[TimedWord]) -> tuple[list[TimedWord], int]:
        """Ensure non-negative, non-overlapping, monotonically ordered word timings."""
        if not words:
            return [], 0

        repaired: list[TimedWord] = []
        overlaps_fixed = 0

        for word in words:
            start = max(0.0, word.start)
            end = max(start + self.min_word_duration, word.end)
            if end - start > self.max_word_duration:
                end = start + self.max_word_duration

            if repaired and start < repaired[-1].end:
                overlaps_fixed += 1
                prev = repaired[-1]
                if self.overlap_strategy == "split":
                    boundary = max(prev.start + 0.001, (prev.end + start) * 0.5)
                    repaired[-1] = TimedWord(
                        prev.text,
                        round(prev.start, 4),
                        round(boundary, 4),
                        prev.confidence,
                        prev.interpolated,
                    )
                    start = boundary
                elif self.overlap_strategy == "clamp_prev":
                    new_prev_end = max(prev.start + 0.001, start)
                    repaired[-1] = TimedWord(
                        prev.text,
                        round(prev.start, 4),
                        round(new_prev_end, 4),
                        prev.confidence,
                        prev.interpolated,
                    )
                    start = new_prev_end
                else:
                    start = prev.end
                if end <= start:
                    end = start + self.min_word_duration

            repaired.append(
                TimedWord(
                    word.text,
                    round(start, 4),
                    round(end, 4),
                    word.confidence,
                    word.interpolated,
                )
            )
        return repaired, overlaps_fixed

    def align_text(
        self,
        reference_text: str,
        timed_words: Sequence[TimedWord],
        *,
        fallback_start: float | None = None,
        fallback_end: float | None = None,
    ) -> AlignmentReport:
        """Align edited/punctuated reference text onto existing timed word anchors."""
        ref_tokens = _TOKEN_RE.findall(reference_text)
        if not ref_tokens:
            return AlignmentReport([], 0, 0, 0, 1.0 if not timed_words else 0.0)
        if not timed_words:
            start = 0.0 if fallback_start is None else fallback_start
            end = start + len(ref_tokens) * 0.35 if fallback_end is None else fallback_end
            distributed = self.distribute_segment(reference_text, start, end)
            return AlignmentReport(distributed, 0, len(distributed), len(ref_tokens), 0.0)

        repaired_hyp, initial_overlaps = self.repair_timestamps(timed_words)
        ref_norm = [_norm_token(tok) for tok in ref_tokens]
        hyp_norm = [_norm_token(w.text) for w in repaired_hyp]
        matcher = SequenceMatcher(a=ref_norm, b=hyp_norm, autojunk=False)

        output: list[TimedWord] = []
        interpolated_count = 0
        unmatched_tokens = 0
        matched_tokens = 0

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for ref_idx, hyp_idx in zip(range(i1, i2), range(j1, j2)):
                    anchor = repaired_hyp[hyp_idx]
                    output.append(
                        TimedWord(
                            text=ref_tokens[ref_idx],
                            start=anchor.start,
                            end=anchor.end,
                            confidence=anchor.confidence,
                            interpolated=anchor.interpolated,
                        )
                    )
                    matched_tokens += 1
            elif tag == "replace":
                span_start = repaired_hyp[j1].start
                span_end = repaired_hyp[j2 - 1].end
                sub_text = " ".join(ref_tokens[i1:i2])
                sub_words = self.distribute_segment(
                    sub_text,
                    span_start,
                    span_end,
                    default_confidence=min(w.confidence for w in repaired_hyp[j1:j2]) * 0.85,
                    interpolated=True,
                )
                output.extend(sub_words)
                interpolated_count += len(sub_words)
                unmatched_tokens += i2 - i1
            elif tag == "insert":
                left = output[-1].end if output else (repaired_hyp[0].start if repaired_hyp else 0.0)
                if j1 < len(repaired_hyp):
                    right = repaired_hyp[j1].start
                else:
                    right = fallback_end if fallback_end is not None else left + (i2 - i1) * 0.3
                if right <= left:
                    right = left + (i2 - i1) * self.min_word_duration * 2.0
                sub_text = " ".join(ref_tokens[i1:i2])
                sub_words = self.distribute_segment(
                    sub_text,
                    left,
                    right,
                    default_confidence=0.5,
                    interpolated=True,
                )
                output.extend(sub_words)
                interpolated_count += len(sub_words)
                unmatched_tokens += i2 - i1

        final_words, final_overlaps = self.repair_timestamps(output)
        ratio = matched_tokens / len(ref_tokens)
        return AlignmentReport(
            aligned_words=final_words,
            overlaps_fixed=initial_overlaps + final_overlaps,
            interpolated_count=interpolated_count,
            unmatched_reference_tokens=unmatched_tokens,
            matched_ratio=round(ratio, 4),
        )

    def find_word_at(self, words: Sequence[TimedWord], timestamp: float) -> TimedWord | None:
        """Locate the word active at `timestamp` seconds using binary search."""
        if not words or timestamp < 0:
            return None
        starts = [word.start for word in words]
        idx = bisect_right(starts, timestamp) - 1
        if idx < 0:
            return None
        candidate = words[idx]
        if candidate.start <= timestamp <= candidate.end:
            return candidate
        return None
