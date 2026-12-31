"""Automatic chapter title generation and hierarchical outline builder."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']{2,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were",
    "been", "will", "would", "could", "should", "about", "there", "their", "they",
    "them", "then", "than", "when", "what", "which", "where", "who", "how", "why",
    "not", "but", "you", "your", "our", "out", "can", "all", "one", "two", "just",
    "like", "into", "over", "also", "more", "some", "very", "yeah", "okay", "right",
    "well", "think", "going", "know", "really", "actually", "let", "lets", "next",
})
_CUE_PREFIX_RE = re.compile(
    r"(?i)^(?:okay[,\s]+|alright[,\s]+|so[,\s]+)?(?:let'?s (?:talk about|move on to|discuss|review|cover)|next up(?: is)?|moving on to|regarding)\s+"
)


def _format_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _tokens(text: str) -> list[str]:
    return [t.casefold() for t in _WORD_RE.findall(text) if t.casefold() not in _STOPWORDS]


@dataclass(frozen=True)
class Chapter:
    """Single meeting chapter with title, time bounds, and outline bullets."""

    index: int
    title: str
    start_time: float
    end_time: float
    keywords: tuple[str, ...]
    bullets: tuple[str, ...]
    speakers: tuple[str, ...]

    @property
    def timestamp_label(self) -> str:
        """Formatted start timecode string."""
        return _format_mmss(self.start_time)

    @property
    def duration_seconds(self) -> float:
        """Chapter duration in seconds."""
        return max(0.0, self.end_time - self.start_time)


@dataclass
class MeetingOutline:
    """Ordered chapter hierarchy representing a meeting's structure."""

    meeting_title: str
    chapters: list[Chapter] = field(default_factory=list)

    def to_markdown(self) -> str:
        """Render this outline as formatted Markdown with clickable-style timecodes."""
        lines = [f"# Outline: {self.meeting_title}", ""]
        for ch in self.chapters:
            lines.append(f"## {ch.index + 1}. [{ch.timestamp_label}] {ch.title}")
            if ch.speakers:
                lines.append(f"_Speakers: {', '.join(ch.speakers)}_")
            for bullet in ch.bullets:
                lines.append(f"- {bullet}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


class ChapterOutlineGenerator:
    """Generate human-readable chapter titles and outlines from utterance groups."""

    name = "chapter_outline"
    version = "1.0.0"

    def __init__(
        self,
        *,
        target_chapters: int = 5,
        bullets_per_chapter: int = 3,
        max_title_words: int = 5,
    ) -> None:
        self.target_chapters = max(1, target_chapters)
        self.bullets_per_chapter = max(1, bullets_per_chapter)
        self.max_title_words = max(2, max_title_words)

    def _partition_uniform(
        self,
        utterances: Sequence[TranscriptUtterance],
    ) -> list[Sequence[TranscriptUtterance]]:
        if not utterances:
            return []
        count = min(self.target_chapters, len(utterances))
        size = math.ceil(len(utterances) / count)
        return [utterances[i : i + size] for i in range(0, len(utterances), size)]

    def _score_title(
        self,
        group: Sequence[TranscriptUtterance],
        idf: dict[str, float],
        used_titles: set[str],
    ) -> tuple[str, tuple[str, ...]]:
        freq = Counter(tok for u in group for tok in _tokens(u.text))
        ranked = sorted(
            freq.items(),
            key=lambda item: (-(item[1] * idf.get(item[0], 1.0)), item[0]),
        )
        keywords = tuple(word for word, _ in ranked[:4])

        # Prefer explicit discourse transition cues in the opening utterances.
        for utt in group[:2]:
            stripped = _CUE_PREFIX_RE.sub("", utt.text.strip())
            if stripped != utt.text.strip():
                clause = re.split(r"[.?!,;:]", stripped, maxsplit=1)[0].strip()
                words = clause.split()[: self.max_title_words]
                if len(words) >= 2:
                    candidate = " ".join(w.capitalize() for w in words)
                    if candidate.casefold() not in used_titles:
                        return candidate, keywords

        title_words = [w.capitalize() for w, _ in ranked[: min(3, self.max_title_words)]]
        candidate = " & ".join(title_words[:2]) if len(title_words) >= 2 else (title_words[0] if title_words else "Discussion")
        if candidate.casefold() in used_titles and len(title_words) >= 3:
            candidate = " / ".join(title_words)
        return candidate, keywords

    def _select_bullets(
        self,
        group: Sequence[TranscriptUtterance],
        keywords: tuple[str, ...],
    ) -> tuple[str, ...]:
        kw_set = set(keywords)
        scored: list[tuple[float, int, str]] = []
        for idx, utt in enumerate(group):
            toks = _tokens(utt.text)
            if len(toks) < 4:
                continue
            overlap = sum(1 for t in toks if t in kw_set)
            length_norm = math.log2(len(toks) + 2)
            score = (overlap + 0.5) / length_norm
            snippet = utt.text.strip()
            if len(snippet) > 140:
                snippet = snippet[:137].rstrip() + "..."
            scored.append((score, idx, f"{utt.speaker}: {snippet}"))
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = sorted(scored[: self.bullets_per_chapter], key=lambda item: item[1])
        return tuple(item[2] for item in chosen)

    def generate(
        self,
        meeting_title: str,
        utterances: Sequence[TranscriptUtterance],
        *,
        chapter_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> MeetingOutline:
        """Build a chapter outline either from explicit `(start, end)` spans or even chunks."""
        if not utterances:
            return MeetingOutline(meeting_title=meeting_title, chapters=[])

        if chapter_ranges:
            groups = [utterances[lo : hi + 1] for lo, hi in chapter_ranges if lo <= hi and lo < len(utterances)]
        else:
            groups = self._partition_uniform(utterances)

        doc_freq: Counter[str] = Counter()
        for grp in groups:
            unique_terms = {tok for u in grp for tok in _tokens(u.text)}
            doc_freq.update(unique_terms)
        n_docs = len(groups)
        idf = {
            term: math.log((n_docs + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }

        chapters: list[Chapter] = []
        used_titles: set[str] = set()
        for idx, grp in enumerate(groups):
            if not grp:
                continue
            title, keywords = self._score_title(grp, idf, used_titles)
            if title.casefold() in used_titles:
                title = f"{title} ({idx + 1})"
            used_titles.add(title.casefold())
            speakers = tuple(dict.fromkeys(u.speaker for u in grp))
            bullets = self._select_bullets(grp, keywords)
            chapters.append(
                Chapter(
                    index=idx,
                    title=title,
                    start_time=grp[0].start,
                    end_time=grp[-1].end,
                    keywords=keywords,
                    bullets=bullets,
                    speakers=speakers,
                )
            )
        return MeetingOutline(meeting_title=meeting_title, chapters=chapters)

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Generate meeting chapters as a standardized `AnalysisResult`."""
        ranges = request.options.get("chapter_ranges")
        outline = self.generate(request.metadata.title, request.utterances, chapter_ranges=ranges)
        findings = tuple(
            AnalysisFinding(
                kind="chapter",
                text=ch.title,
                confidence=0.85,
                start=ch.start_time,
                end=ch.end_time,
                attributes={
                    "index": ch.index,
                    "timestamp": ch.timestamp_label,
                    "keywords": list(ch.keywords),
                    "bullets": list(ch.bullets),
                },
            )
            for ch in outline.chapters
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={"chapter_count": len(outline.chapters)},
            summary=outline.to_markdown(),
        )
