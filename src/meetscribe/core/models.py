"""Core domain models for meetings, speakers, segments, and notes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class NoteKind(str, Enum):
    """Classification of structured notes extracted from a meeting."""

    SUMMARY = "summary"
    DECISION = "decision"
    ACTION = "action"
    QUESTION = "question"
    RISK = "risk"
    HIGHLIGHT = "highlight"


class MeetingSource(str, Enum):
    """Origin system or format of an ingested meeting transcript."""

    WAV = "wav"
    VTT = "vtt"
    SRT = "srt"
    ZOOM = "zoom"
    TEAMS = "teams"
    MEET = "meet"
    MANUAL = "manual"


@dataclass(frozen=True, slots=True)
class Speaker:
    """Participant identified in a meeting transcript."""

    speaker_id: str
    display_name: str
    role: str | None = None
    email: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.speaker_id.strip():
            raise ValueError("speaker_id must be non-empty")
        if not self.display_name.strip():
            raise ValueError("display_name must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        """Serialize speaker fields to a dictionary."""
        return {
            "speaker_id": self.speaker_id,
            "display_name": self.display_name,
            "role": self.role,
            "email": self.email,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Speaker:
        """Construct a :class:`Speaker` from a mapping."""
        return cls(
            speaker_id=str(data["speaker_id"]),
            display_name=str(data.get("display_name") or data["speaker_id"]),
            role=data.get("role"),
            email=data.get("email"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    """Time-aligned utterance attributed to a speaker."""

    segment_id: str
    speaker_id: str
    start_seconds: float
    end_seconds: float
    text: str
    confidence: float | None = None
    language: str = "en"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.segment_id.strip():
            raise ValueError("segment_id must be non-empty")
        if not self.speaker_id.strip():
            raise ValueError("speaker_id must be non-empty")
        if self.start_seconds < 0.0:
            raise ValueError("start_seconds must be non-negative")
        if self.end_seconds < self.start_seconds:
            raise ValueError("end_seconds must be >= start_seconds")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be within [0.0, 1.0]")

    @property
    def duration_seconds(self) -> float:
        """Duration of this utterance in seconds."""
        return round(self.end_seconds - self.start_seconds, 6)

    @property
    def word_count(self) -> int:
        """Count whitespace-delimited words in the segment text."""
        return len(self.text.split())

    def with_text(self, new_text: str) -> TranscriptSegment:
        """Return a copy of this segment with updated text."""
        return TranscriptSegment(
            segment_id=self.segment_id,
            speaker_id=self.speaker_id,
            start_seconds=self.start_seconds,
            end_seconds=self.end_seconds,
            text=new_text,
            confidence=self.confidence,
            language=self.language,
            metadata=dict(self.metadata),
        )

    def overlaps(self, other: TranscriptSegment) -> bool:
        """Return True if this segment overlaps another segment in time."""
        return self.start_seconds < other.end_seconds and other.start_seconds < self.end_seconds

    def to_dict(self) -> dict[str, Any]:
        """Serialize segment fields to a dictionary."""
        return {
            "segment_id": self.segment_id,
            "speaker_id": self.speaker_id,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "text": self.text,
            "confidence": self.confidence,
            "language": self.language,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptSegment:
        """Construct a :class:`TranscriptSegment` from a mapping."""
        return cls(
            segment_id=str(data["segment_id"]),
            speaker_id=str(data["speaker_id"]),
            start_seconds=float(data["start_seconds"]),
            end_seconds=float(data["end_seconds"]),
            text=str(data["text"]),
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            language=str(data.get("language", "en")),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True, slots=True)
class MeetingNote:
    """Structured note, decision, or action item derived from a meeting."""

    note_id: str
    kind: NoteKind
    content: str
    owner: str | None = None
    due_date: str | None = None
    source_segment_ids: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.note_id.strip():
            raise ValueError("note_id must be non-empty")
        if not self.content.strip():
            raise ValueError("content must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        """Serialize note fields to a dictionary."""
        return {
            "note_id": self.note_id,
            "kind": self.kind.value,
            "content": self.content,
            "owner": self.owner,
            "due_date": self.due_date,
            "source_segment_ids": list(self.source_segment_ids),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeetingNote:
        """Construct a :class:`MeetingNote` from a mapping."""
        return cls(
            note_id=str(data["note_id"]),
            kind=NoteKind(data["kind"]),
            content=str(data["content"]),
            owner=data.get("owner"),
            due_date=data.get("due_date"),
            source_segment_ids=tuple(data.get("source_segment_ids") or ()),
            tags=tuple(data.get("tags") or ()),
        )


@dataclass(frozen=True, slots=True)
class Meeting:
    """Aggregate root combining metadata, speakers, transcript segments, and notes."""

    meeting_id: str
    title: str
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    source: MeetingSource = MeetingSource.MANUAL
    speakers: tuple[Speaker, ...] = ()
    segments: tuple[TranscriptSegment, ...] = ()
    notes: tuple[MeetingNote, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.meeting_id.strip():
            raise ValueError("meeting_id must be non-empty")
        if not self.title.strip():
            raise ValueError("title must be non-empty")

    @property
    def duration_seconds(self) -> float:
        """Total spanned duration across all segments."""
        if not self.segments:
            return 0.0
        start = min(seg.start_seconds for seg in self.segments)
        end = max(seg.end_seconds for seg in self.segments)
        return round(end - start, 6)

    @property
    def total_words(self) -> int:
        """Total word count across all transcript segments."""
        return sum(seg.word_count for seg in self.segments)

    def speaker_map(self) -> dict[str, Speaker]:
        """Return speakers indexed by ``speaker_id``."""
        return {speaker.speaker_id: speaker for speaker in self.speakers}

    def segments_by_speaker(self, speaker_id: str) -> list[TranscriptSegment]:
        """Return all segments spoken by the given speaker in chronological order."""
        return sorted(
            (seg for seg in self.segments if seg.speaker_id == speaker_id),
            key=lambda seg: (seg.start_seconds, seg.end_seconds),
        )

    def full_text(self, *, include_speakers: bool = True) -> str:
        """Render the full meeting transcript as plain text."""
        names = {s.speaker_id: s.display_name for s in self.speakers}
        lines: list[str] = []
        for seg in sorted(self.segments, key=lambda s: (s.start_seconds, s.end_seconds)):
            if include_speakers:
                label = names.get(seg.speaker_id, seg.speaker_id)
                lines.append(f"{label}: {seg.text}")
            else:
                lines.append(seg.text)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete meeting object to a JSON-compatible dictionary."""
        return {
            "meeting_id": self.meeting_id,
            "title": self.title,
            "started_at": self.started_at.isoformat(),
            "source": self.source.value,
            "speakers": [s.to_dict() for s in self.speakers],
            "segments": [s.to_dict() for s in self.segments],
            "notes": [n.to_dict() for n in self.notes],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Meeting:
        """Deserialize a :class:`Meeting` from a dictionary payload."""
        started_raw = data.get("started_at")
        started_at = (
            datetime.fromisoformat(started_raw)
            if isinstance(started_raw, str)
            else datetime.now(timezone.utc)
        )
        return cls(
            meeting_id=str(data["meeting_id"]),
            title=str(data["title"]),
            started_at=started_at,
            source=MeetingSource(data.get("source", MeetingSource.MANUAL.value)),
            speakers=tuple(Speaker.from_dict(s) for s in data.get("speakers") or ()),
            segments=tuple(TranscriptSegment.from_dict(s) for s in data.get("segments") or ()),
            notes=tuple(MeetingNote.from_dict(n) for n in data.get("notes") or ()),
            metadata=dict(data.get("metadata") or {}),
        )
