"""Citation marker parsing and transcript quote grounding verification."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Sequence

from meetscribe.memory.base import SearchHit

_CITATION_RE = re.compile(r"\[S(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if len(w) > 1]


def _format_timestamp(ms: int) -> str:
    total_sec = max(0, ms // 1000)
    minutes, seconds = divmod(total_sec, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


@dataclass(frozen=True, slots=True)
class QuoteSpan:
    """Best-matching span inside a source transcript chunk."""

    chunk_id: str
    meeting_id: str
    quote: str
    start_char: int
    end_char: int
    start_ms: int
    end_ms: int
    similarity: float

    @property
    def timestamp_label(self) -> str:
        """Human-readable start timestamp (`MM:SS` or `HH:MM:SS`)."""
        return _format_timestamp(self.start_ms)


@dataclass(frozen=True, slots=True)
class GroundedClaim:
    """Single sentence from an answer annotated with citation verification."""

    claim_text: str
    citation_indices: tuple[int, ...]
    grounded: bool
    confidence: float
    matched_quotes: tuple[QuoteSpan, ...]
    invalid_citations: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class GroundingReport:
    """Aggregate verification summary across all claims in an answer."""

    claims: tuple[GroundedClaim, ...]
    grounding_score: float
    cited_source_indices: tuple[int, ...]
    invalid_citations: tuple[int, ...]
    unsupported_claims: tuple[str, ...]

    @property
    def is_fully_grounded(self) -> bool:
        """True if every claim is supported and no invalid citations appear."""
        return not self.unsupported_claims and not self.invalid_citations


def extract_citation_indices(text: str) -> list[int]:
    """Extract unique 1-based source indices from `[S#]` markers in order."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in _CITATION_RE.finditer(text):
        idx = int(match.group(1))
        if idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def strip_citations(text: str) -> str:
    """Remove `[S#]` markers and normalize surrounding whitespace."""
    cleaned = _CITATION_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")


def find_best_quote(claim: str, hit: SearchHit) -> QuoteSpan:
    """Locate the substring inside `hit.text` best supporting `claim`."""
    claim_clean = strip_citations(claim)
    source = hit.text
    if not source.strip():
        return QuoteSpan(
            chunk_id=hit.chunk_id,
            meeting_id=hit.meeting_id,
            quote="",
            start_char=0,
            end_char=0,
            start_ms=hit.start_ms,
            end_ms=hit.end_ms,
            similarity=0.0,
        )

    lower_claim = claim_clean.lower()
    lower_source = source.lower()
    if lower_claim and lower_claim in lower_source:
        pos = lower_source.index(lower_claim)
        end = pos + len(claim_clean)
        return QuoteSpan(
            chunk_id=hit.chunk_id,
            meeting_id=hit.meeting_id,
            quote=source[pos:end],
            start_char=pos,
            end_char=end,
            start_ms=hit.start_ms,
            end_ms=hit.end_ms,
            similarity=1.0,
        )

    claim_words = set(_normalize_words(claim_clean))
    best_score = -1.0
    best_segment = source[: min(len(source), 240)]
    best_start = 0

    cursor = 0
    for segment in _SENTENCE_SPLIT_RE.split(source):
        seg_clean = segment.strip()
        if not seg_clean:
            continue
        pos = source.find(seg_clean, cursor)
        if pos < 0:
            pos = cursor
        cursor = pos + len(seg_clean)
        seg_words = set(_normalize_words(seg_clean))
        overlap = (
            len(claim_words & seg_words) / len(claim_words)
            if claim_words
            else 0.0
        )
        seq_ratio = SequenceMatcher(None, lower_claim, seg_clean.lower()).ratio()
        score = 0.65 * overlap + 0.35 * seq_ratio
        if score > best_score:
            best_score = score
            best_segment = seg_clean
            best_start = pos

    span_ratio = best_start / max(1, len(source))
    approx_start_ms = hit.start_ms + int(
        (hit.end_ms - hit.start_ms) * span_ratio
    )
    return QuoteSpan(
        chunk_id=hit.chunk_id,
        meeting_id=hit.meeting_id,
        quote=best_segment,
        start_char=best_start,
        end_char=best_start + len(best_segment),
        start_ms=approx_start_ms,
        end_ms=hit.end_ms,
        similarity=round(max(0.0, min(1.0, best_score)), 4),
    )


class CitationGrounder:
    """Verifies inline answer citations against retrieved transcript chunks."""

    def __init__(self, min_similarity: float = 0.35) -> None:
        if not 0.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must lie in [0.0, 1.0]")
        self.min_similarity = min_similarity

    def verify(self, answer: str, hits: Sequence[SearchHit]) -> GroundingReport:
        """Verify every sentence in `answer` against 1-based `hits`."""
        sentences = [
            s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()
        ]
        if not sentences:
            return GroundingReport(
                claims=(),
                grounding_score=1.0,
                cited_source_indices=(),
                invalid_citations=(),
                unsupported_claims=(),
            )

        claims: list[GroundedClaim] = []
        all_cited: set[int] = set()
        all_invalid: set[int] = set()
        unsupported: list[str] = []

        for sentence in sentences:
            indices = extract_citation_indices(sentence)
            valid: list[int] = []
            invalid: list[int] = []
            for idx in indices:
                if 1 <= idx <= len(hits):
                    valid.append(idx)
                    all_cited.add(idx)
                else:
                    invalid.append(idx)
                    all_invalid.add(idx)

            quotes = tuple(find_best_quote(sentence, hits[idx - 1]) for idx in valid)
            best_sim = max((q.similarity for q in quotes), default=0.0)
            is_grounded = bool(valid) and best_sim >= self.min_similarity and not invalid
            if not is_grounded:
                unsupported.append(sentence)

            claims.append(
                GroundedClaim(
                    claim_text=sentence,
                    citation_indices=tuple(indices),
                    grounded=is_grounded,
                    confidence=best_sim,
                    matched_quotes=quotes,
                    invalid_citations=tuple(invalid),
                )
            )

        grounded_count = sum(1 for c in claims if c.grounded)
        score = round(grounded_count / len(claims), 4)
        return GroundingReport(
            claims=tuple(claims),
            grounding_score=score,
            cited_source_indices=tuple(sorted(all_cited)),
            invalid_citations=tuple(sorted(all_invalid)),
            unsupported_claims=tuple(unsupported),
        )

    @staticmethod
    def format_footnotes(
        hits: Sequence[SearchHit], cited_indices: Sequence[int]
    ) -> str:
        """Render markdown footnotes for cited transcript chunks."""
        lines: list[str] = []
        for idx in sorted(set(cited_indices)):
            if not 1 <= idx <= len(hits):
                continue
            hit = hits[idx - 1]
            ts = _format_timestamp(hit.start_ms)
            speakers = ", ".join(hit.speakers) if hit.speakers else "Unknown"
            snippet = hit.text.replace("\n", " ").strip()
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            lines.append(f"[S{idx}] {hit.meeting_id} @ {ts} ({speakers}): \"{snippet}\"")
        return "\n".join(lines)
