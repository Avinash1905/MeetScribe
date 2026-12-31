"""Core data models and protocols for MeetScribe memory and search."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)


def estimate_tokens(text: str) -> int:
    """Estimate token count using a lightweight whitespace heuristic."""
    words = text.split()
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.3)))


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimensions do not match: {len(vec_a)} != {len(vec_b)}"
        )
    if not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class MemoryKind(str, Enum):
    """Supported categories for persisted meeting memories."""

    TRANSCRIPT = "transcript"
    SUMMARY = "summary"
    DECISION = "decision"
    ACTION_ITEM = "action_item"
    QUESTION = "question"
    FOLLOW_UP = "follow_up"
    NOTE = "note"


@dataclass(frozen=True, slots=True)
class TranscriptTurn:
    """A single speaker-attributed utterance inside a meeting transcript."""

    turn_id: str
    meeting_id: str
    speaker: str
    text: str
    start_ms: int
    end_ms: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"Turn end_ms ({self.end_ms}) cannot precede start_ms ({self.start_ms})"
            )

    @property
    def duration_ms(self) -> int:
        """Duration of the utterance in milliseconds."""
        return self.end_ms - self.start_ms

    def format_line(self) -> str:
        """Render the turn as a compact speaker-prefixed line."""
        return f"{self.speaker}: {self.text.strip()}"


@dataclass(frozen=True, slots=True)
class TranscriptChunk:
    """A searchable window spanning one or more consecutive transcript turns."""

    chunk_id: str
    meeting_id: str
    text: str
    start_ms: int
    end_ms: int
    speakers: tuple[str, ...]
    turn_ids: tuple[str, ...]
    token_count: int
    chunk_index: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.end_ms < self.start_ms:
            raise ValueError("Chunk end_ms cannot precede start_ms")
        if self.token_count < 0:
            raise ValueError("Chunk token_count cannot be negative")


@dataclass(frozen=True, slots=True)
class SearchQuery:
    """Structured query parameters accepted by retrievers."""

    text: str
    top_k: int = 10
    min_score: float = 0.0
    meeting_ids: tuple[str, ...] | None = None
    speakers: tuple[str, ...] | None = None
    filters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("SearchQuery top_k must be positive")


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A scored retrieval result pointing back to a transcript chunk."""

    chunk_id: str
    meeting_id: str
    score: float
    text: str
    source: str
    start_ms: int = 0
    end_ms: int = 0
    speakers: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """A durable memory artifact extracted from or attached to a meeting."""

    record_id: str
    meeting_id: str
    kind: MemoryKind
    content: str
    workspace_id: str = "default"
    created_at: datetime = field(default_factory=utc_now)
    tags: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IndexStats:
    """Summary statistics reported by an index or retriever."""

    name: str
    document_count: int
    meeting_count: int
    extra: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Chunker(Protocol):
    """Protocol for splitting transcript turns into searchable chunks."""

    def chunk(self, turns: Sequence[TranscriptTurn]) -> list[TranscriptChunk]:
        """Convert ordered transcript turns into chunks."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for generating dense numeric embeddings for text."""

    @property
    def dimension(self) -> int:
        """Dimensionality of output embedding vectors."""
        ...

    def embed(self, text: str) -> list[float]:
        """Embed a single text string into a vector."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple text strings into vectors."""
        ...


@runtime_checkable
class VectorIndex(Protocol):
    """Protocol for nearest-neighbor vector storage backends."""

    def upsert(
        self,
        item_id: str,
        vector: Sequence[float],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Insert or replace a vector entry."""
        ...

    def delete(self, item_id: str) -> bool:
        """Remove a vector entry by identifier."""
        ...

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        min_score: float = -1.0,
    ) -> list[tuple[str, float, Mapping[str, Any]]]:
        """Return top-k `(item_id, score, metadata)` tuples."""
        ...


@runtime_checkable
class Retriever(Protocol):
    """Protocol implemented by BM25, vector, and hybrid retrievers."""

    def index_chunks(self, chunks: Sequence[TranscriptChunk]) -> int:
        """Add or update chunks in the retriever index."""
        ...

    def delete_meeting(self, meeting_id: str) -> int:
        """Remove all indexed chunks belonging to a meeting."""
        ...

    def search(self, query: SearchQuery) -> list[SearchHit]:
        """Return ranked search hits matching the query."""
        ...

    def stats(self) -> IndexStats:
        """Report current index sizing statistics."""
        ...


@runtime_checkable
class MemoryStore(Protocol):
    """Protocol for storing and querying durable memory records."""

    def put(self, record: MemoryRecord) -> None:
        """Persist or overwrite a memory record."""
        ...

    def get(self, record_id: str) -> MemoryRecord | None:
        """Retrieve a memory record by identifier."""
        ...

    def list_by_meeting(
        self, meeting_id: str, kind: MemoryKind | None = None
    ) -> list[MemoryRecord]:
        """List all memory records associated with a meeting."""
        ...

    def delete(self, record_id: str) -> bool:
        """Delete a memory record by identifier."""
        ...
