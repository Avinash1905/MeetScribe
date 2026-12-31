"""Exact flat vector store with cosine similarity search and JSON persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from meetscribe.memory.base import (
    EmbeddingProvider,
    IndexStats,
    SearchHit,
    SearchQuery,
    TranscriptChunk,
    cosine_similarity,
)


@dataclass(slots=True)
class VectorEntry:
    """Stored vector paired with its source text and metadata."""

    item_id: str
    vector: list[float]
    norm: float
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _vector_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _matches_metadata(
    entry_meta: Mapping[str, Any], filters: Mapping[str, Any]
) -> bool:
    for key, expected in filters.items():
        actual = entry_meta.get(key)
        if isinstance(expected, (list, tuple, set, frozenset)):
            if isinstance(actual, (list, tuple, set, frozenset)):
                if not set(actual).intersection(expected):
                    return False
            elif actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class FlatVectorStore:
    """Brute-force exact cosine similarity store backed by a Python dict."""

    def __init__(self, dimension: int, store_normalized: bool = True) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.store_normalized = store_normalized
        self._entries: dict[str, VectorEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def _validate(self, vector: Sequence[float]) -> list[float]:
        if len(vector) != self.dimension:
            raise ValueError(
                f"Expected vector of dimension {self.dimension}, got {len(vector)}"
            )
        return [float(x) for x in vector]

    def upsert(
        self,
        item_id: str,
        vector: Sequence[float],
        metadata: Mapping[str, Any] | None = None,
        text: str = "",
    ) -> None:
        """Insert or replace a vector entry."""
        vec = self._validate(vector)
        norm = _vector_norm(vec)
        if self.store_normalized and norm > 0.0:
            inv = 1.0 / norm
            vec = [x * inv for x in vec]
            norm = 1.0
        self._entries[item_id] = VectorEntry(
            item_id=item_id,
            vector=vec,
            norm=norm,
            text=text,
            metadata=dict(metadata or {}),
        )

    def get(self, item_id: str) -> VectorEntry | None:
        """Return an entry by ID, or None if missing."""
        return self._entries.get(item_id)

    def delete(self, item_id: str) -> bool:
        """Remove a vector entry by ID."""
        return self._entries.pop(item_id, None) is not None

    def delete_where(self, predicate: Callable[[VectorEntry], bool]) -> int:
        """Delete all entries satisfying `predicate` and return count removed."""
        to_remove = [key for key, entry in self._entries.items() if predicate(entry)]
        for key in to_remove:
            del self._entries[key]
        return len(to_remove)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        min_score: float = -1.0,
        filters: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float, Mapping[str, Any]]]:
        """Return top-k `(item_id, cosine_score, metadata)` sorted descending."""
        if top_k <= 0 or not self._entries:
            return []
        qvec = self._validate(query_vector)
        qnorm = _vector_norm(qvec)
        if qnorm == 0.0:
            return []
        if self.store_normalized:
            inv_q = 1.0 / qnorm
            qvec = [x * inv_q for x in qvec]

        heap: list[tuple[float, str, VectorEntry]] = []
        for entry in self._entries.values():
            if filters and not _matches_metadata(entry.metadata, filters):
                continue
            if entry.norm == 0.0:
                score = 0.0
            elif self.store_normalized:
                score = sum(a * b for a, b in zip(qvec, entry.vector))
            else:
                score = cosine_similarity(qvec, entry.vector)
            if score < min_score:
                continue
            if len(heap) < top_k:
                heapq.heappush(heap, (score, entry.item_id, entry))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, entry.item_id, entry))

        heap.sort(key=lambda item: (-item[0], item[1]))
        return [(entry.item_id, score, dict(entry.metadata)) for score, _, entry in heap]

    def save_json(self, path: str | Path) -> None:
        """Persist the vector store contents to a JSON file."""
        payload = {
            "dimension": self.dimension,
            "store_normalized": self.store_normalized,
            "entries": [
                {
                    "item_id": e.item_id,
                    "vector": e.vector,
                    "norm": e.norm,
                    "text": e.text,
                    "metadata": e.metadata,
                }
                for e in self._entries.values()
            ],
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> FlatVectorStore:
        """Load a vector store previously saved with `save_json`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(
            dimension=int(data["dimension"]),
            store_normalized=bool(data.get("store_normalized", True)),
        )
        for row in data.get("entries", []):
            store._entries[row["item_id"]] = VectorEntry(
                item_id=row["item_id"],
                vector=[float(v) for v in row["vector"]],
                norm=float(row["norm"]),
                text=row.get("text", ""),
                metadata=dict(row.get("metadata", {})),
            )
        return store


class VectorRetriever:
    """`Retriever` implementation pairing an `EmbeddingProvider` with `FlatVectorStore`."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        store: FlatVectorStore | None = None,
    ) -> None:
        self.embedder = embedder
        self.store = store or FlatVectorStore(dimension=embedder.dimension)

    def index_chunks(self, chunks: Sequence[TranscriptChunk]) -> int:
        """Embed and upsert a batch of transcript chunks."""
        if not chunks:
            return 0
        vectors = self.embedder.embed_batch([chunk.text for chunk in chunks])
        for chunk, vec in zip(chunks, vectors):
            meta = {
                **chunk.metadata,
                "meeting_id": chunk.meeting_id,
                "start_ms": chunk.start_ms,
                "end_ms": chunk.end_ms,
                "speakers": list(chunk.speakers),
                "chunk_index": chunk.chunk_index,
            }
            self.store.upsert(chunk.chunk_id, vec, metadata=meta, text=chunk.text)
        return len(chunks)

    def delete_meeting(self, meeting_id: str) -> int:
        """Delete all vectors belonging to `meeting_id`."""
        return self.store.delete_where(
            lambda entry: entry.metadata.get("meeting_id") == meeting_id
        )

    def search(self, query: SearchQuery) -> list[SearchHit]:
        """Run semantic cosine similarity search against indexed chunks."""
        filters = dict(query.filters)
        if query.meeting_ids:
            filters["meeting_id"] = list(query.meeting_ids)
        if query.speakers:
            filters["speakers"] = list(query.speakers)
        qvec = self.embedder.embed(query.text)
        results = self.store.search(
            qvec,
            top_k=query.top_k,
            min_score=query.min_score,
            filters=filters or None,
        )
        hits: list[SearchHit] = []
        for item_id, score, meta in results:
            entry = self.store.get(item_id)
            if entry is None:
                continue
            hits.append(
                SearchHit(
                    chunk_id=item_id,
                    meeting_id=str(meta.get("meeting_id", "")),
                    score=score,
                    text=entry.text,
                    source="vector",
                    start_ms=int(meta.get("start_ms", 0)),
                    end_ms=int(meta.get("end_ms", 0)),
                    speakers=tuple(meta.get("speakers", ())),
                    metadata=meta,
                )
            )
        return hits

    def stats(self) -> IndexStats:
        """Return counts of indexed chunks and unique meetings."""
        meetings = {
            e.metadata.get("meeting_id")
            for e in self.store._entries.values()
            if e.metadata.get("meeting_id") is not None
        }
        return IndexStats(
            name="vector",
            document_count=len(self.store),
            meeting_count=len(meetings),
            extra={"dimension": self.store.dimension},
        )
