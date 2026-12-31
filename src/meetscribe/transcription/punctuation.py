"""Heuristic sentence boundary detection, capitalization, and punctuation fixer."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from meetscribe.core.models import TranscriptSegment

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "no",
        "approx",
        "inc",
        "ltd",
    }
)

_QUESTION_STARTERS: frozenset[str] = frozenset(
    {
        "who",
        "what",
        "when",
        "where",
        "why",
        "how",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "have",
        "has",
        "may",
        "might",
    }
)

_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_MISSING_SPACE_AFTER_PUNCT_RE = re.compile(r"([,.;:!?])([A-Za-z])")
_COLLAPSED_TERMINAL_RE = re.compile(r"([!?]){2,}")
_MULTI_DOT_RE = re.compile(r"\.{2,}")
_MULTI_SPACE_RE = re.compile(r"\s+")
_STANDALONE_I_RE = re.compile(r"\bi\b")
_SENTENCE_CAP_RE = re.compile(r"(^|[.!?]\s+)([a-z])")
_WORD_BOUNDARY_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class PunctuationConfig:
    """Configuration options for heuristic punctuation repair."""

    capitalize_sentences: bool = True
    capitalize_pronoun_i: bool = True
    infer_questions: bool = True
    append_terminal_punctuation: bool = True
    normalize_ellipsis: bool = True
    insert_conjunction_commas: bool = False


def looks_like_question(sentence: str) -> bool:
    """Return True if an unpunctuated clause heuristically reads as a question."""
    stripped = sentence.strip().rstrip(".!?")
    if not stripped:
        return False
    tokens = _WORD_BOUNDARY_RE.split(stripped)
    first = tokens[0].lower().strip("\"'(")
    if first in _QUESTION_STARTERS and len(tokens) >= 2:
        return True
    lowered = stripped.lower()
    return lowered.endswith(("right", "correct", "make sense", "okay"))


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting common abbreviations."""
    normalized = _MULTI_SPACE_RE.sub(" ", text).strip()
    if not normalized:
        return []

    sentences: list[str] = []
    start = 0
    for idx, ch in enumerate(normalized):
        if ch not in ".!?":
            continue
        is_end = idx + 1 == len(normalized) or normalized[idx + 1].isspace()
        if not is_end:
            continue
        if ch == ".":
            prefix = normalized[start:idx].rstrip()
            last_token = prefix.split()[-1].lower() if prefix.split() else ""
            if last_token in _ABBREVIATIONS or (len(last_token) == 1 and last_token.isalpha()):
                continue
        candidate = normalized[start : idx + 1].strip()
        if candidate:
            sentences.append(candidate)
        start = idx + 1

    trailing = normalized[start:].strip()
    if trailing:
        sentences.append(trailing)
    return sentences


def fix_punctuation_spacing(text: str, *, normalize_ellipsis: bool = True) -> str:
    """Normalize whitespace around punctuation marks and collapse duplicates."""
    working = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    working = _COLLAPSED_TERMINAL_RE.sub(r"\1", working)
    if normalize_ellipsis:
        working = _MULTI_DOT_RE.sub("...", working)
    # Preserve decimals and abbreviations like e.g. / 3.14 by only spacing before letters
    # when not part of a known short dotted token.
    def _add_space(match: re.Match[str]) -> str:
        punct, nxt = match.group(1), match.group(2)
        if punct == "." and nxt.islower():
            return match.group(0)
        return f"{punct} {nxt}"

    working = _MISSING_SPACE_AFTER_PUNCT_RE.sub(_add_space, working)
    return _MULTI_SPACE_RE.sub(" ", working).strip()


class PunctuationFixer:
    """Restore clean spacing, capitalization, and terminal punctuation on ASR text."""

    def __init__(self, config: PunctuationConfig | None = None) -> None:
        self.config = config or PunctuationConfig()

    def fix_text(self, text: str) -> str:
        """Apply punctuation, capitalization, and sentence-boundary repairs."""
        if not text.strip():
            return ""
        working = fix_punctuation_spacing(
            text,
            normalize_ellipsis=self.config.normalize_ellipsis,
        )
        if self.config.insert_conjunction_commas:
            working = re.sub(
                r"(?<!,)\s+(however|therefore|moreover|meanwhile)\s+",
                r", \1, ",
                working,
                flags=re.IGNORECASE,
            )
        if self.config.capitalize_pronoun_i:
            working = _STANDALONE_I_RE.sub("I", working)
        if self.config.capitalize_sentences:
            working = _SENTENCE_CAP_RE.sub(
                lambda m: f"{m.group(1)}{m.group(2).upper()}",
                working,
            )
        if self.config.append_terminal_punctuation and working[-1] not in ".!?":
            if self.config.infer_questions and looks_like_question(working):
                working += "?"
            else:
                working += "."
        return working

    def fix_segments(self, segments: Sequence[TranscriptSegment]) -> list[TranscriptSegment]:
        """Repair punctuation across a sequence of transcript segments."""
        return [seg.with_text(self.fix_text(seg.text)) for seg in segments]

    def merge_sentence_fragments(
        self,
        segments: Sequence[TranscriptSegment],
        *,
        max_gap_seconds: float = 0.8,
    ) -> list[TranscriptSegment]:
        """Join adjacent same-speaker fragments that do not end with terminal punctuation."""
        if not segments:
            return []
        ordered = sorted(segments, key=lambda s: (s.start_seconds, s.end_seconds))
        merged: list[TranscriptSegment] = [ordered[0]]
        for seg in ordered[1:]:
            prev = merged[-1]
            gap = seg.start_seconds - prev.end_seconds
            incomplete = bool(prev.text.strip()) and prev.text.strip()[-1] not in ".!?"
            if prev.speaker_id == seg.speaker_id and incomplete and gap <= max_gap_seconds:
                combined_text = self.fix_text(f"{prev.text.rstrip()} {seg.text.lstrip()}")
                merged[-1] = TranscriptSegment(
                    segment_id=prev.segment_id,
                    speaker_id=prev.speaker_id,
                    start_seconds=prev.start_seconds,
                    end_seconds=max(prev.end_seconds, seg.end_seconds),
                    text=combined_text,
                    confidence=prev.confidence,
                    language=prev.language,
                    metadata=dict(prev.metadata),
                )
            else:
                merged.append(seg)
        return merged
