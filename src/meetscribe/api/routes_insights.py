"""Summary, topic, action item, speaker stats, and search routes."""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from meetscribe.api.app import MeetScribeStore, utc_now_iso
from meetscribe.api.schemas import (
    ActionItem,
    ActionItemCreateRequest,
    ActionItemUpdateRequest,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SummaryResponse,
    TopicItem,
    model_to_dict,
    validate_action_status,
    validate_priority,
)

try:
    from fastapi import APIRouter, HTTPException

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    APIRouter = Any  # type: ignore[misc,assignment]
    HTTPException = None  # type: ignore[assignment]
    HAS_FASTAPI = False

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
        "about", "into", "your", "our", "are", "was", "were", "been", "being", "not",
        "but", "can", "could", "should", "they", "them", "there", "then", "also",
    }
)


def _tokenize(text: str) -> List[str]:
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 2 and tok not in _STOPWORDS]


def extract_topics(segments: List[Dict[str, Any]], max_topics: int = 5) -> List[Dict[str, Any]]:
    """Derive lightweight keyword-clustered topics from transcript segments."""
    counts: Counter[str] = Counter()
    keyword_segs: Dict[str, List[str]] = defaultdict(list)
    for seg in segments:
        tokens = set(_tokenize(seg.get("text", "")))
        for tok in tokens:
            counts[tok] += 1
            keyword_segs[tok].append(seg["id"])
    topics: List[Dict[str, Any]] = []
    total = max(1, sum(counts.values()))
    for word, freq in counts.most_common(max_topics):
        topics.append(
            model_to_dict(
                TopicItem(
                    label=word.capitalize(),
                    score=round(freq / total, 4),
                    keywords=[word],
                    segment_ids=keyword_segs[word][:5],
                )
            )
        )
    return topics


def compute_speaker_stats(store: MeetScribeStore, meeting_id: str) -> Dict[str, Any]:
    """Compute talk time, segment count, and word count per speaker."""
    with store._lock:
        if meeting_id not in store.meetings:
            raise KeyError(f"Meeting not found: {meeting_id}")
        segments = list(store.transcripts.get(meeting_id, []))
    buckets: Dict[str, Dict[str, Any]] = {}
    total_ms = 0
    for seg in segments:
        speaker = seg["speaker"]
        dur_ms = max(0, int(seg["end_ms"]) - int(seg["start_ms"]))
        words = len(seg["text"].split())
        total_ms += dur_ms
        entry = buckets.setdefault(
            speaker,
            {"speaker": speaker, "segment_count": 0, "word_count": 0, "talk_time_ms": 0},
        )
        entry["segment_count"] += 1
        entry["word_count"] += words
        entry["talk_time_ms"] += dur_ms
    speakers = []
    for entry in buckets.values():
        share = round((entry["talk_time_ms"] / total_ms) * 100.0, 2) if total_ms > 0 else 0.0
        speakers.append({**entry, "talk_time_pct": share})
    speakers.sort(key=lambda s: s["talk_time_ms"], reverse=True)
    return {"meeting_id": meeting_id, "total_talk_time_ms": total_ms, "speakers": speakers}


def generate_summary(store: MeetScribeStore, meeting_id: str, actor: str = "api") -> Dict[str, Any]:
    """Generate an extractive summary, decisions list, and topics for a meeting."""
    with store._lock:
        if meeting_id not in store.meetings:
            raise KeyError(f"Meeting not found: {meeting_id}")
        meeting = store.meetings[meeting_id]
        segments = list(store.transcripts.get(meeting_id, []))

    decision_markers = ("decided", "agreed", "approve", "approved", "ship", "finalize", "decision")
    key_points = [seg["text"] for seg in segments[:5]]
    decisions = [
        seg["text"]
        for seg in segments
        if any(marker in seg["text"].lower() for marker in decision_markers)
    ]
    topics = extract_topics(segments)
    if segments:
        speakers = sorted({seg["speaker"] for seg in segments})
        overview = (
            f"{meeting['title']} included {len(segments)} transcript segments "
            f"across {len(speakers)} speaker(s): {', '.join(speakers[:5])}."
        )
    else:
        overview = f"{meeting['title']} currently has no transcript segments."

    summary = model_to_dict(
        SummaryResponse(
            meeting_id=meeting_id,
            overview=overview,
            key_points=key_points,
            decisions=decisions,
            topics=[TopicItem(**t) for t in topics],
            generated_at=utc_now_iso(),
        )
    )
    with store._lock:
        store.summaries[meeting_id] = summary
    store.record_audit("summary.generated", actor=actor, resource_type="summary", resource_id=meeting_id)
    return summary


def get_summary(store: MeetScribeStore, meeting_id: str) -> Dict[str, Any]:
    with store._lock:
        if meeting_id not in store.meetings:
            raise KeyError(f"Meeting not found: {meeting_id}")
        summary = store.summaries.get(meeting_id)
    if summary is None:
        return generate_summary(store, meeting_id)
    return dict(summary)


def list_action_items(
    store: MeetScribeStore,
    meeting_id: Optional[str] = None,
    status: Optional[str] = None,
    owner: Optional[str] = None,
) -> Dict[str, Any]:
    with store._lock:
        items = list(store.action_items.values())
    if meeting_id:
        items = [i for i in items if i["meeting_id"] == meeting_id]
    if status:
        normalized = validate_action_status(status)
        items = [i for i in items if i["status"] == normalized]
    if owner:
        items = [i for i in items if i["owner"].lower() == owner.lower()]
    items.sort(key=lambda i: i.get("created_at", ""), reverse=True)
    return {"items": items, "total": len(items)}


def create_action_item(
    store: MeetScribeStore,
    payload: Dict[str, Any] | ActionItemCreateRequest,
    actor: str = "api",
) -> Dict[str, Any]:
    req = payload if isinstance(payload, ActionItemCreateRequest) else ActionItemCreateRequest(**payload)
    priority = validate_priority(req.priority)
    with store._lock:
        if req.meeting_id not in store.meetings:
            raise KeyError(f"Meeting not found: {req.meeting_id}")
    item_id = f"act_{uuid.uuid4().hex[:10]}"
    record = model_to_dict(
        ActionItem(
            id=item_id,
            meeting_id=req.meeting_id,
            title=req.title.strip(),
            owner=req.owner.strip() or "unassigned",
            due_date=req.due_date,
            priority=priority,
            status="open",
            source_segment_id=req.source_segment_id,
            created_at=utc_now_iso(),
        )
    )
    with store._lock:
        store.action_items[item_id] = record
    store.record_audit("action.created", actor=actor, resource_type="action_item", resource_id=item_id)
    return record


def update_action_item(
    store: MeetScribeStore,
    item_id: str,
    payload: Dict[str, Any] | ActionItemUpdateRequest,
    actor: str = "api",
) -> Dict[str, Any]:
    req = payload if isinstance(payload, ActionItemUpdateRequest) else ActionItemUpdateRequest(**payload)
    with store._lock:
        item = store.action_items.get(item_id)
        if item is None:
            raise KeyError(f"Action item not found: {item_id}")
        if req.title is not None:
            item["title"] = req.title.strip()
        if req.owner is not None:
            item["owner"] = req.owner.strip()
        if req.due_date is not None:
            item["due_date"] = req.due_date
        if req.priority is not None:
            item["priority"] = validate_priority(req.priority)
        if req.status is not None:
            item["status"] = validate_action_status(req.status)
        updated = dict(item)
    store.record_audit("action.updated", actor=actor, resource_type="action_item", resource_id=item_id)
    return updated


def delete_action_item(store: MeetScribeStore, item_id: str, actor: str = "api") -> Dict[str, Any]:
    with store._lock:
        if item_id not in store.action_items:
            raise KeyError(f"Action item not found: {item_id}")
        store.action_items.pop(item_id)
    store.record_audit("action.deleted", actor=actor, resource_type="action_item", resource_id=item_id)
    return {"deleted": True, "id": item_id}


def search_meetings(store: MeetScribeStore, payload: Dict[str, Any] | SearchRequest) -> Dict[str, Any]:
    """Perform BM25-inspired keyword search across transcript segments."""
    req = payload if isinstance(payload, SearchRequest) else SearchRequest(**payload)
    query_terms = _tokenize(req.query) or [req.query.lower().strip()]

    with store._lock:
        docs: List[tuple[str, str, Dict[str, Any], List[str]]] = []
        for mid, meeting in store.meetings.items():
            if req.meeting_id and mid != req.meeting_id:
                continue
            for seg in store.transcripts.get(mid, []):
                if req.speaker and seg["speaker"].lower() != req.speaker.lower():
                    continue
                tokens = _tokenize(seg["text"])
                docs.append((mid, meeting["title"], seg, tokens))

    n_docs = len(docs)
    if n_docs == 0:
        return model_to_dict(SearchResponse(query=req.query, hits=[], total=0))

    avg_len = max(1.0, sum(len(d[3]) for d in docs) / n_docs)
    df: Counter[str] = Counter()
    for _, _, _, tokens in docs:
        unique = set(tokens)
        for term in query_terms:
            if term in unique:
                df[term] += 1

    k1, b = 1.5, 0.75
    hits: List[SearchHit] = []
    for mid, title, seg, tokens in docs:
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avg_len)
            score += idf * (freq * (k1 + 1.0)) / max(denom, 1e-6)
        if score <= 0.0 and req.query.lower() in seg["text"].lower():
            score = 0.25
        if score > 0.0:
            hits.append(
                SearchHit(
                    meeting_id=mid,
                    meeting_title=title,
                    segment_id=seg["id"],
                    speaker=seg["speaker"],
                    start_ms=seg["start_ms"],
                    snippet=seg["text"][:220],
                    score=round(score, 4),
                )
            )
    hits.sort(key=lambda h: h.score, reverse=True)
    limited = hits[: req.limit]
    return model_to_dict(SearchResponse(query=req.query, hits=limited, total=len(hits)))


def build_insights_router(store: MeetScribeStore) -> Any:
    """Return a FastAPI APIRouter for insights endpoints or fallback route specs."""
    if not HAS_FASTAPI:
        return [
            {"method": "POST", "path": "/api/v1/search", "handler": lambda payload: search_meetings(store, payload)},
            {"method": "GET", "path": "/api/v1/actions", "handler": lambda meeting_id=None, status=None, owner=None: list_action_items(store, meeting_id, status, owner)},
        ]

    router = APIRouter(prefix="/api/v1", tags=["insights"])

    @router.post("/meetings/{meeting_id}/summary")
    def _gen_summary(meeting_id: str) -> Dict[str, Any]:
        try:
            return generate_summary(store, meeting_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/meetings/{meeting_id}/summary")
    def _get_summary(meeting_id: str) -> Dict[str, Any]:
        try:
            return get_summary(store, meeting_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/meetings/{meeting_id}/speakers")
    def _speakers(meeting_id: str) -> Dict[str, Any]:
        try:
            return compute_speaker_stats(store, meeting_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/actions")
    def _list_actions(meeting_id: Optional[str] = None, status: Optional[str] = None, owner: Optional[str] = None) -> Dict[str, Any]:
        try:
            return list_action_items(store, meeting_id=meeting_id, status=status, owner=owner)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/actions", status_code=201)
    def _create_action(payload: ActionItemCreateRequest) -> Dict[str, Any]:
        try:
            return create_action_item(store, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.patch("/actions/{item_id}")
    def _update_action(item_id: str, payload: ActionItemUpdateRequest) -> Dict[str, Any]:
        try:
            return update_action_item(store, item_id, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/actions/{item_id}")
    def _delete_action(item_id: str) -> Dict[str, Any]:
        try:
            return delete_action_item(store, item_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/search")
    def _search(payload: SearchRequest) -> Dict[str, Any]:
        return search_meetings(store, payload)

    return router
