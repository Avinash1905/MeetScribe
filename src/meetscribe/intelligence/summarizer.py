"""Extractive TextRank meeting summarizer with MMR diversity selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Sequence

from .base import AnalysisFinding, AnalysisRequest, AnalysisResult, TranscriptUtterance


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{1,}")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were",
    "been", "will", "would", "could", "should", "about", "there", "their", "they",
    "them", "then", "than", "when", "what", "which", "where", "who", "how", "why",
    "not", "but", "you", "your", "our", "out", "can", "all", "one", "two", "just",
    "like", "into", "over", "also", "more", "some", "very", "yeah", "okay", "right",
    "well", "think", "going", "know", "really", "actually", "maybe", "here", "does",
})


def _tokenize(text: str) -> list[str]:
    return [tok.casefold() for tok in _TOKEN_RE.findall(text) if tok.casefold() not in _STOPWORDS]


@dataclass(frozen=True)
class RankedSentence:
    """Extracted sentence candidate paired with TextRank score and provenance."""

    index: int
    speaker: str
    text: str
    start: float
    end: float
    score: float


@dataclass
class SummaryOutput:
    """Result returned by `TextRankSummarizer.summarize`."""

    sentences: list[RankedSentence] = field(default_factory=list)
    compression_ratio: float = 0.0
    iterations: int = 0
    converged: bool = True

    @property
    def text(self) -> str:
        """Join selected summary sentences in chronological order."""
        return " ".join(s.text for s in self.sentences)

    def to_bullets(self) -> list[str]:
        """Format extracted sentences as speaker-attributed bullets."""
        return [f"{s.speaker}: {s.text}" for s in self.sentences]


class TextRankSummarizer:
    """Summarize meetings extractively via PageRank over a sentence similarity graph."""

    name = "textrank_summarizer"
    version = "1.0.0"

    def __init__(
        self,
        *,
        max_sentences: int = 5,
        damping: float = 0.85,
        max_iterations: int = 60,
        tolerance: float = 1e-5,
        mmr_lambda: float = 0.72,
        min_words: int = 5,
    ) -> None:
        if not (0.0 < damping < 1.0):
            raise ValueError("damping must be between 0 and 1.")
        if not (0.0 <= mmr_lambda <= 1.0):
            raise ValueError("mmr_lambda must be within [0, 1].")
        self.max_sentences = max(1, max_sentences)
        self.damping = damping
        self.max_iterations = max(5, max_iterations)
        self.tolerance = tolerance
        self.mmr_lambda = mmr_lambda
        self.min_words = max(1, min_words)

    def _expand_candidates(self, utterances: Sequence[TranscriptUtterance]) -> list[RankedSentence]:
        candidates: list[RankedSentence] = []
        idx = 0
        for utt in utterances:
            for sent in _SENT_SPLIT_RE.split(utt.text.strip()):
                cleaned = sent.strip()
                if len(cleaned.split()) < self.min_words:
                    continue
                candidates.append(
                    RankedSentence(idx, utt.speaker, cleaned, utt.start, utt.end, 0.0)
                )
                idx += 1
        return candidates

    def _build_tfidf_vectors(self, sentences: Sequence[RankedSentence]) -> list[dict[str, float]]:
        token_lists = [_tokenize(s.text) for s in sentences]
        doc_freq: Counter[str] = Counter()
        for toks in token_lists:
            doc_freq.update(set(toks))
        n = len(sentences)
        vectors: list[dict[str, float]] = []
        for toks in token_lists:
            counts = Counter(toks)
            vec = {
                term: (1.0 + math.log(tf)) * (math.log((n + 1) / (doc_freq[term] + 1)) + 1.0)
                for term, tf in counts.items()
            }
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            vectors.append({k: v / norm for k, v in vec.items()})
        return vectors

    @staticmethod
    def _dot(left: dict[str, float], right: dict[str, float]) -> float:
        if len(left) > len(right):
            left, right = right, left
        return sum(val * right.get(term, 0.0) for term, val in left.items())

    def _run_pagerank(self, matrix: list[list[float]]) -> tuple[list[float], int, bool]:
        n = len(matrix)
        if n == 0:
            return [], 0, True
        row_sums = [sum(row) for row in matrix]
        scores = [1.0 / n] * n
        base = (1.0 - self.damping) / n
        converged = False
        iters = 0

        for it in range(1, self.max_iterations + 1):
            iters = it
            new_scores = [base] * n
            dangling = sum(scores[j] for j in range(n) if row_sums[j] == 0.0) / n
            for i in range(n):
                rank_sum = dangling
                for j in range(n):
                    if i != j and row_sums[j] > 0.0 and matrix[j][i] > 0.0:
                        rank_sum += scores[j] * (matrix[j][i] / row_sums[j])
                new_scores[i] = base + self.damping * rank_sum
            delta = max(abs(new_scores[i] - scores[i]) for i in range(n))
            scores = new_scores
            if delta < self.tolerance:
                converged = True
                break
        return scores, iters, converged

    def _select_mmr(
        self,
        scores: Sequence[float],
        matrix: Sequence[Sequence[float]],
        limit: int,
    ) -> list[int]:
        if len(scores) <= limit:
            return list(range(len(scores)))
        max_score = max(scores) or 1.0
        norm_scores = [s / max_score for s in scores]
        selected: list[int] = []
        remaining = set(range(len(scores)))

        while len(selected) < limit and remaining:
            best_idx = -1
            best_mmr = -1e9
            for idx in sorted(remaining):
                redundancy = max((matrix[idx][s] for s in selected), default=0.0)
                mmr = self.mmr_lambda * norm_scores[idx] - (1.0 - self.mmr_lambda) * redundancy
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = idx
            selected.append(best_idx)
            remaining.remove(best_idx)
        return sorted(selected)

    def summarize(
        self,
        utterances: Sequence[TranscriptUtterance],
        *,
        max_sentences: int | None = None,
    ) -> SummaryOutput:
        """Rank sentences with TextRank and return the top diverse summary sentences."""
        limit = self.max_sentences if max_sentences is None else max(1, max_sentences)
        candidates = self._expand_candidates(utterances)
        if not candidates:
            return SummaryOutput()

        vectors = self._build_tfidf_vectors(candidates)
        n = len(candidates)
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                sim = self._dot(vectors[i], vectors[j])
                matrix[i][j] = sim
                matrix[j][i] = sim

        scores, iters, converged = self._run_pagerank(matrix)
        chosen_indices = self._select_mmr(scores, matrix, limit)
        selected = [
            RankedSentence(
                index=candidates[idx].index,
                speaker=candidates[idx].speaker,
                text=candidates[idx].text,
                start=candidates[idx].start,
                end=candidates[idx].end,
                score=round(scores[idx], 4),
            )
            for idx in chosen_indices
        ]
        total_words = max(1, sum(u.word_count for u in utterances))
        summary_words = sum(len(s.text.split()) for s in selected)
        return SummaryOutput(
            sentences=selected,
            compression_ratio=round(summary_words / total_words, 4),
            iterations=iters,
            converged=converged,
        )

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Execute TextRank summarization against a meeting `AnalysisRequest`."""
        limit = request.options.get("max_sentences")
        output = self.summarize(request.utterances, max_sentences=limit)
        findings = tuple(
            AnalysisFinding(
                kind="summary_sentence",
                text=sent.text,
                confidence=min(1.0, sent.score * len(output.sentences) if output.sentences else sent.score),
                speaker=sent.speaker,
                start=sent.start,
                end=sent.end,
                attributes={"rank_score": sent.score, "sentence_index": sent.index},
            )
            for sent in output.sentences
        )
        return AnalysisResult(
            analyzer_name=self.name,
            meeting_id=request.metadata.meeting_id,
            findings=findings,
            metrics={
                "sentence_count": len(output.sentences),
                "compression_ratio": output.compression_ratio,
                "converged": output.converged,
            },
            summary=output.text,
        )
