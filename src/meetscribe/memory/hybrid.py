"""Hybrid Reciprocal Rank Fusion (RRF) retriever for meeting transcripts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from meetscribe.memory.base import (
    IndexStats,
    Retriever,
    SearchHit,
    SearchQuery,
    TranscriptChunk,
)


@dataclass(frozen=True, slots=True)
class HybridConfig:
    """Tuning parameters for multi-retriever hybrid fusion."""

    rrf_k: int = 60
    candidate_multiplier: int = 3
    max_hits_per_meeting: int | None = None
    min_fused_score: float = 0.0

    def __post_init__(self) -> None:
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if self.candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be positive")
        if self.max_hits_per_meeting is not None and self.max_hits_per_meeting <= 0:
            raise ValueError("max_hits_per_meeting must be positive when set")


@dataclass(frozen=True, slots=True)
class WeightedRetriever:
    """Pairs a retriever backend with its display name and fusion weight."""

    name: str
    retriever: Retriever
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Retriever name cannot be empty")
        if self.weight < 0.0:
            raise ValueError("Retriever weight cannot be negative")


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[SearchHit]],
    weights: Mapping[str, float] | None = None,
    rrf_k: int = 60,
) -> list[SearchHit]:
    """Merge ranked hit lists using weighted Reciprocal Rank Fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    effective_weights = weights or {}
    fused_scores: dict[str, float] = {}
    best_hit: dict[str, SearchHit] = {}
    provenance: dict[str, dict[str, dict[str, float | int]]] = {}

    for source_name, hits in ranked_lists.items():
        weight = effective_weights.get(source_name, 1.0)
        if weight == 0.0:
            continue
        seen_in_source: set[str] = set()
        rank = 0
        for hit in hits:
            if hit.chunk_id in seen_in_source:
                continue
            seen_in_source.add(hit.chunk_id)
            rank += 1
            contribution = weight / (rrf_k + rank)
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + contribution
            provenance.setdefault(hit.chunk_id, {})[source_name] = {
                "rank": rank,
                "raw_score": hit.score,
                "rrf": contribution,
            }
            if hit.chunk_id not in best_hit or len(hit.text) > len(best_hit[hit.chunk_id].text):
                best_hit[hit.chunk_id] = hit

    results: list[SearchHit] = []
    for chunk_id, total_score in fused_scores.items():
        base = best_hit[chunk_id]
        meta = dict(base.metadata)
        meta["fusion"] = provenance[chunk_id]
        results.append(
            SearchHit(
                chunk_id=base.chunk_id,
                meeting_id=base.meeting_id,
                score=total_score,
                text=base.text,
                source="hybrid_rrf",
                start_ms=base.start_ms,
                end_ms=base.end_ms,
                speakers=base.speakers,
                metadata=meta,
            )
        )
    results.sort(key=lambda h: (-h.score, h.chunk_id))
    return results


def linear_score_fusion(
    ranked_lists: Mapping[str, Sequence[SearchHit]],
    weights: Mapping[str, float] | None = None,
) -> list[SearchHit]:
    """Merge ranked hit lists using per-source min-max normalization."""
    effective_weights = weights or {}
    fused_scores: dict[str, float] = {}
    best_hit: dict[str, SearchHit] = {}
    provenance: dict[str, dict[str, float]] = {}

    for source_name, hits in ranked_lists.items():
        if not hits:
            continue
        weight = effective_weights.get(source_name, 1.0)
        if weight == 0.0:
            continue
        raw_scores = [h.score for h in hits]
        low = min(raw_scores)
        high = max(raw_scores)
        span = high - low
        for hit in hits:
            norm = 1.0 if span == 0.0 else (hit.score - low) / span
            contrib = weight * norm
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + contrib
            provenance.setdefault(hit.chunk_id, {})[source_name] = norm
            best_hit.setdefault(hit.chunk_id, hit)

    results = [
        SearchHit(
            chunk_id=best_hit[cid].chunk_id,
            meeting_id=best_hit[cid].meeting_id,
            score=score,
            text=best_hit[cid].text,
            source="hybrid_linear",
            start_ms=best_hit[cid].start_ms,
            end_ms=best_hit[cid].end_ms,
            speakers=best_hit[cid].speakers,
            metadata={**best_hit[cid].metadata, "normalized_scores": provenance[cid]},
        )
        for cid, score in fused_scores.items()
    ]
    results.sort(key=lambda h: (-h.score, h.chunk_id))
    return results


class HybridRetriever:
    """Combines multiple `Retriever` backends via weighted RRF."""

    def __init__(
        self,
        retrievers: Sequence[WeightedRetriever],
        config: HybridConfig | None = None,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever requires at least one retriever")
        names = [r.name for r in retrievers]
        if len(names) != len(set(names)):
            raise ValueError("Retriever names must be unique")
        self._retrievers = list(retrievers)
        self.config = config or HybridConfig()

    def index_chunks(self, chunks: Sequence[TranscriptChunk]) -> int:
        """Index chunks across all configured sub-retrievers."""
        indexed = 0
        for entry in self._retrievers:
            indexed = max(indexed, entry.retriever.index_chunks(chunks))
        return indexed

    def delete_meeting(self, meeting_id: str) -> int:
        """Delete a meeting from all configured sub-retrievers."""
        removed = 0
        for entry in self._retrievers:
            removed = max(removed, entry.retriever.delete_meeting(meeting_id))
        return removed

    def search(self, query: SearchQuery) -> list[SearchHit]:
        """Run sub-retrievers and fuse results with weighted RRF."""
        candidate_k = max(query.top_k, query.top_k * self.config.candidate_multiplier)
        sub_query = SearchQuery(
            text=query.text,
            top_k=candidate_k,
            min_score=query.min_score,
            meeting_ids=query.meeting_ids,
            speakers=query.speakers,
            filters=dict(query.filters),
        )
        ranked: dict[str, list[SearchHit]] = {}
        weights: dict[str, float] = {}
        for entry in self._retrievers:
            if entry.weight == 0.0:
                continue
            ranked[entry.name] = entry.retriever.search(sub_query)
            weights[entry.name] = entry.weight

        fused = reciprocal_rank_fusion(
            ranked_lists=ranked,
            weights=weights,
            rrf_k=self.config.rrf_k,
        )
        filtered = [h for h in fused if h.score >= self.config.min_fused_score]
        if self.config.max_hits_per_meeting is not None:
            per_meeting: dict[str, int] = {}
            capped: list[SearchHit] = []
            for hit in filtered:
                count = per_meeting.get(hit.meeting_id, 0)
                if count >= self.config.max_hits_per_meeting:
                    continue
                per_meeting[hit.meeting_id] = count + 1
                capped.append(hit)
            filtered = capped
        return filtered[: query.top_k]

    def stats(self) -> IndexStats:
        """Aggregate index statistics from all sub-retrievers."""
        sub_stats = [entry.retriever.stats() for entry in self._retrievers]
        doc_count = max((s.document_count for s in sub_stats), default=0)
        meeting_count = max((s.meeting_count for s in sub_stats), default=0)
        return IndexStats(
            name="hybrid_rrf",
            document_count=doc_count,
            meeting_count=meeting_count,
            extra={
                "rrf_k": self.config.rrf_k,
                "backends": {
                    entry.name: {"weight": entry.weight, "docs": stat.document_count}
                    for entry, stat in zip(self._retrievers, sub_stats)
                },
            },
        )
