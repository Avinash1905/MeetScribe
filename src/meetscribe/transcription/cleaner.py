"""Filler-word, stutter, repetition, and non-speech disfluency cleaner."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from meetscribe.core.models import TranscriptSegment

DEFAULT_FILLER_WORDS: tuple[str, ...] = (
    "um",
    "uh",
    "uhh",
    "umm",
    "erm",
    "er",
    "ah",
    "ahh",
    "hmm",
)

DEFAULT_FILLER_PHRASES: tuple[str, ...] = (
    "you know",
    "i mean",
    "kind of like",
    "sort of like",
)

_ANNOTATION_RE = re.compile(r"\[(?:music|laughter|applause|cough|sigh|inaudible|crosstalk)\]", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_MULTI_COMMA_RE = re.compile(r",\s*,+")
_LEADING_PUNCT_RE = re.compile(r"^[\s,;]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_WORD_REPEAT_RE = re.compile(r"\b([A-Za-z']+)\s+\1\b", re.IGNORECASE)
_BIGRAM_REPEAT_RE = re.compile(r"\b([A-Za-z']+\s+[A-Za-z']+)\s+\1\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class CleanerConfig:
    """Rules controlling filler and disfluency removal."""

    filler_words: tuple[str, ...] = DEFAULT_FILLER_WORDS
    filler_phrases: tuple[str, ...] = DEFAULT_FILLER_PHRASES
    remove_fillers: bool = True
    remove_filler_phrases: bool = False
    collapse_stutters: bool = True
    collapse_bigram_repeats: bool = True
    strip_annotations: bool = True
    preserve_leading_capital: bool = True


@dataclass(frozen=True, slots=True)
class CleanupStats:
    """Counts of text normalizations applied during cleaning."""

    original_words: int
    cleaned_words: int
    fillers_removed: int
    stutters_collapsed: int
    annotations_removed: int

    @property
    def words_removed(self) -> int:
        """Total word count delta between input and cleaned output."""
        return max(0, self.original_words - self.cleaned_words)

    def to_dict(self) -> dict[str, int]:
        """Serialize cleanup statistics to a dictionary."""
        return {
            "original_words": self.original_words,
            "cleaned_words": self.cleaned_words,
            "words_removed": self.words_removed,
            "fillers_removed": self.fillers_removed,
            "stutters_collapsed": self.stutters_collapsed,
            "annotations_removed": self.annotations_removed,
        }


def _build_word_pattern(words: Sequence[str]) -> re.Pattern[str] | None:
    escaped = [re.escape(word.strip()) for word in words if word.strip()]
    if not escaped:
        return None
    joined = "|".join(sorted(escaped, key=len, reverse=True))
    return re.compile(rf"(?:^|\s)(?:{joined})(?:[,\-]*)(?=\s|$|[.,!?;:])", re.IGNORECASE)


def _build_phrase_pattern(phrases: Sequence[str]) -> re.Pattern[str] | None:
    escaped = [re.escape(p.strip()).replace(r"\ ", r"\s+") for p in phrases if p.strip()]
    if not escaped:
        return None
    joined = "|".join(sorted(escaped, key=len, reverse=True))
    return re.compile(rf"(?:^|,\s*|\s)(?:{joined})(?:,)?(?=\s|$|[.,!?;:])", re.IGNORECASE)


class TranscriptCleaner:
    """Remove spoken fillers, stutters, and bracketed noise annotations."""

    def __init__(self, config: CleanerConfig | None = None) -> None:
        self.config = config or CleanerConfig()
        self._word_re = _build_word_pattern(self.config.filler_words)
        self._phrase_re = _build_phrase_pattern(self.config.filler_phrases)

    def clean_text(self, text: str) -> tuple[str, CleanupStats]:
        """Clean a single utterance string and return ``(cleaned_text, stats)``."""
        if not text.strip():
            return "", CleanupStats(0, 0, 0, 0, 0)

        original_words = len(text.split())
        was_capitalized = text.lstrip()[:1].isupper()
        working = text
        annotations_removed = 0
        fillers_removed = 0
        stutters_collapsed = 0

        if self.config.strip_annotations:
            working, annotations_removed = _ANNOTATION_RE.subn(" ", working)

        if self.config.remove_filler_phrases and self._phrase_re is not None:
            working, count = self._phrase_re.subn(" ", working)
            fillers_removed += count

        if self.config.remove_fillers and self._word_re is not None:
            while True:
                working, count = self._word_re.subn(" ", working)
                if count == 0:
                    break
                fillers_removed += count

        if self.config.collapse_bigram_repeats:
            while True:
                working, count = _BIGRAM_REPEAT_RE.subn(r"\1", working)
                if count == 0:
                    break
                stutters_collapsed += count

        if self.config.collapse_stutters:
            while True:
                working, count = _WORD_REPEAT_RE.subn(r"\1", working)
                if count == 0:
                    break
                stutters_collapsed += count

        working = _MULTI_COMMA_RE.sub(",", working)
        working = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", working)
        working = _LEADING_PUNCT_RE.sub("", working)
        working = _MULTI_SPACE_RE.sub(" ", working).strip()

        if self.config.preserve_leading_capital and was_capitalized and working:
            working = working[0].upper() + working[1:]

        cleaned_words = len(working.split())
        return working, CleanupStats(
            original_words=original_words,
            cleaned_words=cleaned_words,
            fillers_removed=fillers_removed,
            stutters_collapsed=stutters_collapsed,
            annotations_removed=annotations_removed,
        )

    def clean_segments(
        self,
        segments: Sequence[TranscriptSegment],
        *,
        drop_empty: bool = True,
    ) -> tuple[list[TranscriptSegment], CleanupStats]:
        """Clean all segments and aggregate cleanup statistics."""
        cleaned: list[TranscriptSegment] = []
        total_orig = 0
        total_clean = 0
        total_fillers = 0
        total_stutters = 0
        total_annotations = 0

        for seg in segments:
            new_text, stats = self.clean_text(seg.text)
            total_orig += stats.original_words
            total_clean += stats.cleaned_words
            total_fillers += stats.fillers_removed
            total_stutters += stats.stutters_collapsed
            total_annotations += stats.annotations_removed
            if not new_text and drop_empty:
                continue
            cleaned.append(seg.with_text(new_text))

        return cleaned, CleanupStats(
            original_words=total_orig,
            cleaned_words=total_clean,
            fillers_removed=total_fillers,
            stutters_collapsed=total_stutters,
            annotations_removed=total_annotations,
        )
