"""In-memory Okapi BM25 inverted index for meeting transcript search."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from typing import Mapping, Sequence

from meetscribe.memory.base import IndexStats, SearchHit, SearchQuery, TranscriptChunk

_WORD_RE = re.compile(r"[a-z0-9']+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
        "from", "has", "have", "in", "is", "it", "of", "on", "or", "that",
        "the", "this", "to", "was", "were", "will", "with",
    }
)


def tokenize_bm25(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text into normalized lowercase terms for BM25 indexing."""
    tokens = [tok.strip("'") for tok in _WORD_RE.findall(text.lower())]
    if remove_stopwords:
        return [tok for tok in tokens if tok and tok not in STOPWORDS]
    return [tok for tok in tokens if tok]


@dataclass(frozen=True, slots=True)
class BM25Config:
    """Hyperparameters for Okapi BM25 scoring."""

    k1: float = 1.5
    b: float = 0.75
    phrase_boost: float = 0.25
    remove_stopwords: bool = True

    def __post_init__(self) -> None:
        if self.k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= self.b <= 1.0:
            raise ValueError("b must lie in [0.0, 1.0]")
        if self.phrase_boost < 0:
            raise ValueError("phrase_boost must be non-negative")


@dataclass(slots=True)
class _IndexedChunk:
    chunk: TranscriptChunk
    term_freqs: Counter[str]
    length: int
    lowered_text: str


class BM25Index:
    """Inverted-index Okapi BM25 retriever supporting updates and deletions."""

    def __init__(self, config: BM25Config | None = None) -> None:
        self.config = config or BM25Config()
        self._docs: dict[str, _IndexedChunk] = {}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._meeting_chunks: dict[str, set[str]] = defaultdict(set)
        self._total_tokens = 0

    def __len__(self) -> int:
        return len(self._docs)

    @property
    def avg_doc_length(self) -> float:
        """Average indexed document length in tokens."""
        if not self._docs:
            return 0.0
        return self._total_tokens / len(self._docs)

    def index_chunks(self, chunks: Sequence[TranscriptChunk]) -> int:
        """Index or replace a sequence of transcript chunks."""
        count = 0
        for chunk in chunks:
            self._remove_chunk(chunk.chunk_id)
            tokens = tokenize_bm25(chunk.text, self.config.remove_stopwords)
            freqs = Counter(tokens)
            record = _IndexedChunk(
                chunk=chunk,
                term_freqs=freqs,
                length=len(tokens),
                lowered_text=chunk.text.lower(),
            )
            self._docs[chunk.chunk_id] = record
            self._meeting_chunks[chunk.meeting_id].add(chunk.chunk_id)
            self._total_tokens += record.length
            for term, tf in freqs.items():
                self._postings[term][chunk.chunk_id] = tf
            count += 1
        return count

    def _remove_chunk(self, chunk_id: str) -> bool:
        existing = self._docs.pop(chunk_id, None)
        if existing is None:
            return False
        self._total_tokens -= existing.length
        meeting_set = self._meeting_chunks.get(existing.chunk.meeting_id)
        if meeting_set is not None:
            meeting_set.discard(chunk_id)
            if not meeting_set:
                del self._meeting_chunks[existing.chunk.meeting_id]
        for term in existing.term_freqs:
            posting = self._postings.get(term)
            if posting is not None:
                posting.pop(chunk_id, None)
                if not posting:
                    del self._postings[term]
        return True

    def delete_meeting(self, meeting_id: str) -> int:
        """Remove all indexed chunks associated with `meeting_id`."""
        chunk_ids = list(self._meeting_chunks.get(meeting_id, ()))
        removed = 0
        for chunk_id in chunk_ids:
            if self._remove_chunk(chunk_id):
                removed += 1
        return removed

    def idf(self, term: str) -> float:
        """Compute BM25 inverse document frequency for `term`."""
        n_docs = len(self._docs)
        if n_docs == 0:
            return 0.0
        df = len(self._postings.get(term, ()))
        if df == 0:
            return 0.0
        return math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)

    def _passes_filters(
        self, chunk: TranscriptChunk, query: SearchQuery
    ) -> bool:
        if query.meeting_ids and chunk.meeting_id not in query.meeting_ids:
            return False
        if query.speakers and not set(chunk.speakers).intersection(query.speakers):
            return False
        for key, expected in query.filters.items():
            if chunk.metadata.get(key) != expected:
                return False
        return True

    def score_terms(
        self, query_terms: Sequence[str], raw_phrase: str = ""
    ) -> dict[str, float]:
        """Compute BM25 scores for all documents matching any query term."""
        n_docs = len(self._docs)
        if n_docs == 0 or not query_terms:
            return {}
        avgdl = self.avg_doc_length or 1.0
        k1 = self.config.k1
        b = self.config.b
        scores: dict[str, float] = defaultdict(float)

        query_counts = Counter(query_terms)
        for term, qtf in query_counts.items():
            posting = self._postings.get(term)
            if not posting:
                continue
            term_idf = self.idf(term)
            for chunk_id, tf in posting.items():
                doc = self._docs[chunk_id]
                norm = 1.0 - b + b * (doc.length / avgdl)
                tf_component = (tf * (k1 + 1.0)) / (tf + k1 * norm)
                scores[chunk_id] += term_idf * tf_component * (1.0 + 0.1 * (qtf - 1))

        lowered_phrase = raw_phrase.strip().lower()
        if lowered_phrase and " " in lowered_phrase and self.config.phrase_boost > 0:
            for chunk_id in list(scores):
                if lowered_phrase in self._docs[chunk_id].lowered_text:
                    scores[chunk_id] *= 1.0 + self.config.phrase_boost
        return dict(scores)

    def search(self, query: SearchQuery) -> list[SearchHit]:
        """Search indexed transcript chunks using Okapi BM25 ranking."""
        terms = tokenize_bm25(query.text, self.config.remove_stopwords)
        if not terms:
            return []
        raw_scores = self.score_terms(terms, raw_phrase=query.text)
        hits: list[SearchHit] = []
        for chunk_id, score in raw_scores.items():
            if score < query.min_score:
                continue
            doc = self._docs[chunk_id]
            if not self._passes_filters(doc.chunk, query):
                continue
            chunk = doc.chunk
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    meeting_id=chunk.meeting_id,
                    score=score,
                    text=chunk.text,
                    source="bm25",
                    start_ms=chunk.start_ms,
                    end_ms=chunk.end_ms,
                    speakers=chunk.speakers,
                    metadata=dict(chunk.metadata),
                )
            )
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[: query.top_k]

    def term_document_frequencies(self) -> Mapping[str, int]:
        """Return mapping of term to number of documents containing it."""
        return {term: len(posting) for term, posting in self._postings.items()}

    def stats(self) -> IndexStats:
        """Report index size, meeting count, vocabulary size, and average length."""
        return IndexStats(
            name="bm25",
            document_count=len(self._docs),
            meeting_count=len(self._meeting_chunks),
            extra={
                "vocabulary_size": len(self._postings),
                "avg_doc_length": round(self.avg_doc_length, 2),
            },
        )
