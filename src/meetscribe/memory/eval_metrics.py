"""Offline retrieval evaluation metrics: Recall@K, Precision@K, MRR, MAP, and NDCG."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from meetscribe.memory.base import Retriever, SearchQuery


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")


def _relevance_for(doc_id: str, relevant: Mapping[str, float] | set[str]) -> float:
    if isinstance(relevant, Mapping):
        return max(0.0, float(relevant.get(doc_id, 0.0)))
    return 1.0 if doc_id in relevant else 0.0


def _positive_docs(relevant: Mapping[str, float] | set[str]) -> set[str]:
    if isinstance(relevant, Mapping):
        return {doc_id for doc_id, grade in relevant.items() if grade > 0.0}
    return set(relevant)


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant: Mapping[str, float] | set[str],
    k: int,
) -> float:
    """Fraction of relevant items retrieved within the top `k` results."""
    _validate_k(k)
    positives = _positive_docs(relevant)
    if not positives:
        return 0.0
    hits = len(set(ranked_ids[:k]) & positives)
    return hits / len(positives)


def precision_at_k(
    ranked_ids: Sequence[str],
    relevant: Mapping[str, float] | set[str],
    k: int,
) -> float:
    """Fraction of top `k` results that are relevant."""
    _validate_k(k)
    positives = _positive_docs(relevant)
    top = list(dict.fromkeys(ranked_ids[:k]))
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in positives)
    return hits / k


def hit_rate_at_k(
    ranked_ids: Sequence[str],
    relevant: Mapping[str, float] | set[str],
    k: int,
) -> float:
    """Return 1.0 if at least one relevant item appears in top `k`, else 0.0."""
    _validate_k(k)
    positives = _positive_docs(relevant)
    return 1.0 if any(doc_id in positives for doc_id in ranked_ids[:k]) else 0.0


def reciprocal_rank(
    ranked_ids: Sequence[str],
    relevant: Mapping[str, float] | set[str],
    k: int | None = None,
) -> float:
    """Reciprocal of the 1-based rank of the first relevant result."""
    if k is not None:
        _validate_k(k)
    positives = _positive_docs(relevant)
    cutoff = ranked_ids[:k] if k is not None else ranked_ids
    for rank, doc_id in enumerate(cutoff, start=1):
        if doc_id in positives:
            return 1.0 / rank
    return 0.0


def average_precision(
    ranked_ids: Sequence[str],
    relevant: Mapping[str, float] | set[str],
    k: int | None = None,
) -> float:
    """Average Precision (AP) across relevant positions up to optional cutoff `k`."""
    if k is not None:
        _validate_k(k)
    positives = _positive_docs(relevant)
    if not positives:
        return 0.0
    cutoff = ranked_ids[:k] if k is not None else ranked_ids
    seen: set[str] = set()
    hits = 0
    total_prec = 0.0
    for rank, doc_id in enumerate(cutoff, start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        if doc_id in positives:
            hits += 1
            total_prec += hits / rank
    return total_prec / len(positives)


def dcg_at_k(
    ranked_ids: Sequence[str],
    relevant: Mapping[str, float] | set[str],
    k: int,
) -> float:
    """Discounted Cumulative Gain using `2^rel - 1` gains and log2 discount."""
    _validate_k(k)
    total = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rel = _relevance_for(doc_id, relevant)
        if rel > 0.0:
            total += (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1.0)
    return total


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevant: Mapping[str, float] | set[str],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain (NDCG@K) in `[0.0, 1.0]`."""
    _validate_k(k)
    if isinstance(relevant, Mapping):
        ideal_rels = sorted((max(0.0, float(v)) for v in relevant.values()), reverse=True)
    else:
        ideal_rels = [1.0] * len(relevant)
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels[:k], start=1):
        if rel > 0.0:
            idcg += (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1.0)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, relevant, k) / idcg


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Benchmark query paired with ground-truth relevant chunk IDs."""

    query_id: str
    query_text: str
    relevant: dict[str, float]
    meeting_ids: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Macro-averaged evaluation metrics across a benchmark suite."""

    num_queries: int
    k_values: tuple[int, ...]
    mrr: float
    map_score: float
    recall: dict[int, float]
    precision: dict[int, float]
    ndcg: dict[int, float]
    hit_rate: dict[int, float]
    per_query: dict[str, dict[str, float]]


def evaluate_retriever(
    retriever: Retriever,
    cases: Sequence[EvalCase],
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> EvalReport:
    """Run all `EvalCase` queries against `retriever` and aggregate IR metrics."""
    ks = tuple(sorted(set(k_values)))
    if not ks:
        raise ValueError("k_values must not be empty")
    for k in ks:
        _validate_k(k)
    if not cases:
        return EvalReport(
            num_queries=0,
            k_values=ks,
            mrr=0.0,
            map_score=0.0,
            recall={k: 0.0 for k in ks},
            precision={k: 0.0 for k in ks},
            ndcg={k: 0.0 for k in ks},
            hit_rate={k: 0.0 for k in ks},
            per_query={},
        )

    max_k = ks[-1]
    rr_sum = 0.0
    ap_sum = 0.0
    recall_sums = {k: 0.0 for k in ks}
    prec_sums = {k: 0.0 for k in ks}
    ndcg_sums = {k: 0.0 for k in ks}
    hit_sums = {k: 0.0 for k in ks}
    per_query: dict[str, dict[str, float]] = {}

    for case in cases:
        hits = retriever.search(
            SearchQuery(
                text=case.query_text,
                top_k=max_k,
                meeting_ids=case.meeting_ids,
            )
        )
        ranked_ids = [h.chunk_id for h in hits]
        rr = reciprocal_rank(ranked_ids, case.relevant, k=max_k)
        ap = average_precision(ranked_ids, case.relevant, k=max_k)
        rr_sum += rr
        ap_sum += ap

        q_metrics: dict[str, float] = {"rr": round(rr, 4), "ap": round(ap, 4)}
        for k in ks:
            rec = recall_at_k(ranked_ids, case.relevant, k)
            pre = precision_at_k(ranked_ids, case.relevant, k)
            ndc = ndcg_at_k(ranked_ids, case.relevant, k)
            hr = hit_rate_at_k(ranked_ids, case.relevant, k)
            recall_sums[k] += rec
            prec_sums[k] += pre
            ndcg_sums[k] += ndc
            hit_sums[k] += hr
            q_metrics[f"recall@{k}"] = round(rec, 4)
            q_metrics[f"ndcg@{k}"] = round(ndc, 4)
        per_query[case.query_id] = q_metrics

    n = float(len(cases))
    return EvalReport(
        num_queries=len(cases),
        k_values=ks,
        mrr=round(rr_sum / n, 4),
        map_score=round(ap_sum / n, 4),
        recall={k: round(recall_sums[k] / n, 4) for k in ks},
        precision={k: round(prec_sums[k] / n, 4) for k in ks},
        ndcg={k: round(ndcg_sums[k] / n, 4) for k in ks},
        hit_rate={k: round(hit_sums[k] / n, 4) for k in ks},
        per_query=per_query,
    )
