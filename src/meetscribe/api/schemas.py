"""API request/response schemas with Pydantic and dataclass fallback support."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Type, TypeVar

try:
    from pydantic import BaseModel, Field

    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover - exercised when pydantic is absent
    BaseModel = object  # type: ignore[misc,assignment]
    Field = None  # type: ignore[assignment]
    HAS_PYDANTIC = False

T = TypeVar("T")

VALID_ACTION_STATUSES = ("open", "in_progress", "done", "cancelled")
VALID_PRIORITIES = ("low", "medium", "high")
VALID_INTEGRATION_KINDS = ("slack", "webhook", "calendar_ics", "jira", "linear")
VALID_EXPORT_FORMATS = ("json", "vtt", "srt", "md")


def model_to_dict(obj: Any) -> Dict[str, Any]:
    """Serialize either a Pydantic model (v1/v2), dataclass, or dict to a plain dict."""
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    raise TypeError(f"Unsupported schema object: {type(obj)!r}")


if HAS_PYDANTIC:

    class SchemaBase(BaseModel):
        def to_dict(self) -> Dict[str, Any]:
            return model_to_dict(self)

    class HealthResponse(SchemaBase):
        status: str = "ok"
        service: str = "meetscribe"
        version: str = "0.1.0"
        timestamp: str = ""

    class ErrorResponse(SchemaBase):
        error: str
        detail: str = ""
        request_id: Optional[str] = None

    class SpeakerSegment(SchemaBase):
        id: str
        speaker: str
        start_ms: int = Field(ge=0)
        end_ms: int = Field(ge=0)
        text: str
        confidence: float = Field(default=0.95, ge=0.0, le=1.0)

    class MeetingCreateRequest(SchemaBase):
        title: str = Field(min_length=1, max_length=240)
        scheduled_at: Optional[str] = None
        participants: List[str] = Field(default_factory=list)
        tags: List[str] = Field(default_factory=list)
        language: str = "en"

    class MeetingResponse(SchemaBase):
        id: str
        title: str
        status: str = "created"
        created_at: str = ""
        scheduled_at: Optional[str] = None
        duration_seconds: float = 0.0
        participants: List[str] = Field(default_factory=list)
        tags: List[str] = Field(default_factory=list)
        language: str = "en"
        audio_filename: Optional[str] = None
        audio_bytes: int = 0
        segment_count: int = 0

    class MeetingListResponse(SchemaBase):
        items: List[MeetingResponse] = Field(default_factory=list)
        total: int = 0

    class UploadAudioRequest(SchemaBase):
        filename: str = Field(min_length=1)
        content_type: str = "audio/wav"
        duration_seconds: float = Field(default=0.0, ge=0.0)
        size_bytes: int = Field(default=0, ge=0)
        transcript_text: Optional[str] = None

    class UploadAudioResponse(SchemaBase):
        meeting_id: str
        audio_filename: str
        size_bytes: int
        status: str = "transcribed"
        segments_created: int = 0

    class TranscriptResponse(SchemaBase):
        meeting_id: str
        segments: List[SpeakerSegment] = Field(default_factory=list)
        full_text: str = ""
        word_count: int = 0

    class TopicItem(SchemaBase):
        label: str
        score: float = Field(default=0.0, ge=0.0)
        keywords: List[str] = Field(default_factory=list)
        segment_ids: List[str] = Field(default_factory=list)

    class SummaryResponse(SchemaBase):
        meeting_id: str
        overview: str
        key_points: List[str] = Field(default_factory=list)
        decisions: List[str] = Field(default_factory=list)
        topics: List[TopicItem] = Field(default_factory=list)
        generated_at: str = ""

    class ActionItemCreateRequest(SchemaBase):
        meeting_id: str
        title: str = Field(min_length=1, max_length=300)
        owner: str = "unassigned"
        due_date: Optional[str] = None
        priority: str = "medium"
        source_segment_id: Optional[str] = None

    class ActionItemUpdateRequest(SchemaBase):
        title: Optional[str] = None
        owner: Optional[str] = None
        due_date: Optional[str] = None
        priority: Optional[str] = None
        status: Optional[str] = None

    class ActionItem(SchemaBase):
        id: str
        meeting_id: str
        title: str
        owner: str = "unassigned"
        due_date: Optional[str] = None
        priority: str = "medium"
        status: str = "open"
        source_segment_id: Optional[str] = None
        created_at: str = ""

    class SearchRequest(SchemaBase):
        query: str = Field(min_length=1)
        limit: int = Field(default=10, ge=1, le=100)
        meeting_id: Optional[str] = None
        speaker: Optional[str] = None

    class SearchHit(SchemaBase):
        meeting_id: str
        meeting_title: str
        segment_id: str
        speaker: str
        start_ms: int
        snippet: str
        score: float

    class SearchResponse(SchemaBase):
        query: str
        hits: List[SearchHit] = Field(default_factory=list)
        total: int = 0

    class IntegrationConfig(SchemaBase):
        name: str
        kind: str
        enabled: bool = True
        endpoint_url: Optional[str] = None
        channel: Optional[str] = None
        events: List[str] = Field(default_factory=lambda: ["summary.created", "action.created"])

    class IntegrationResponse(SchemaBase):
        id: str
        name: str
        kind: str
        enabled: bool = True
        endpoint_url: Optional[str] = None
        channel: Optional[str] = None
        events: List[str] = Field(default_factory=list)
        created_at: str = ""
        last_status: str = "configured"

    class AuditEvent(SchemaBase):
        id: str
        timestamp: str
        action: str
        actor: str = "system"
        resource_type: str = "meeting"
        resource_id: Optional[str] = None
        metadata: Dict[str, Any] = Field(default_factory=dict)

    class AuditLogResponse(SchemaBase):
        events: List[AuditEvent] = Field(default_factory=list)
        total: int = 0

else:  # pragma: no cover - stdlib dataclass fallback

    class _DataclassBase:
        def to_dict(self) -> Dict[str, Any]:
            return asdict(self)

    @dataclass
    class HealthResponse(_DataclassBase):  # type: ignore[no-redef]
        status: str = "ok"
        service: str = "meetscribe"
        version: str = "0.1.0"
        timestamp: str = ""

    @dataclass
    class ErrorResponse(_DataclassBase):  # type: ignore[no-redef]
        error: str = ""
        detail: str = ""
        request_id: Optional[str] = None

    @dataclass
    class SpeakerSegment(_DataclassBase):  # type: ignore[no-redef]
        id: str = ""
        speaker: str = ""
        start_ms: int = 0
        end_ms: int = 0
        text: str = ""
        confidence: float = 0.95

        def __post_init__(self) -> None:
            if self.start_ms < 0 or self.end_ms < 0:
                raise ValueError("timestamps must be non-negative")
            if not (0.0 <= self.confidence <= 1.0):
                raise ValueError("confidence must be in [0.0, 1.0]")

    @dataclass
    class MeetingCreateRequest(_DataclassBase):  # type: ignore[no-redef]
        title: str = ""
        scheduled_at: Optional[str] = None
        participants: List[str] = field(default_factory=list)
        tags: List[str] = field(default_factory=list)
        language: str = "en"

        def __post_init__(self) -> None:
            if not self.title or len(self.title) > 240:
                raise ValueError("title must be 1..240 characters")

    @dataclass
    class MeetingResponse(_DataclassBase):  # type: ignore[no-redef]
        id: str = ""
        title: str = ""
        status: str = "created"
        created_at: str = ""
        scheduled_at: Optional[str] = None
        duration_seconds: float = 0.0
        participants: List[str] = field(default_factory=list)
        tags: List[str] = field(default_factory=list)
        language: str = "en"
        audio_filename: Optional[str] = None
        audio_bytes: int = 0
        segment_count: int = 0

    @dataclass
    class MeetingListResponse(_DataclassBase):  # type: ignore[no-redef]
        items: List[MeetingResponse] = field(default_factory=list)
        total: int = 0

    @dataclass
    class UploadAudioRequest(_DataclassBase):  # type: ignore[no-redef]
        filename: str = ""
        content_type: str = "audio/wav"
        duration_seconds: float = 0.0
        size_bytes: int = 0
        transcript_text: Optional[str] = None

    @dataclass
    class UploadAudioResponse(_DataclassBase):  # type: ignore[no-redef]
        meeting_id: str = ""
        audio_filename: str = ""
        size_bytes: int = 0
        status: str = "transcribed"
        segments_created: int = 0

    @dataclass
    class TranscriptResponse(_DataclassBase):  # type: ignore[no-redef]
        meeting_id: str = ""
        segments: List[SpeakerSegment] = field(default_factory=list)
        full_text: str = ""
        word_count: int = 0

    @dataclass
    class TopicItem(_DataclassBase):  # type: ignore[no-redef]
        label: str = ""
        score: float = 0.0
        keywords: List[str] = field(default_factory=list)
        segment_ids: List[str] = field(default_factory=list)

    @dataclass
    class SummaryResponse(_DataclassBase):  # type: ignore[no-redef]
        meeting_id: str = ""
        overview: str = ""
        key_points: List[str] = field(default_factory=list)
        decisions: List[str] = field(default_factory=list)
        topics: List[TopicItem] = field(default_factory=list)
        generated_at: str = ""

    @dataclass
    class ActionItemCreateRequest(_DataclassBase):  # type: ignore[no-redef]
        meeting_id: str = ""
        title: str = ""
        owner: str = "unassigned"
        due_date: Optional[str] = None
        priority: str = "medium"
        source_segment_id: Optional[str] = None

    @dataclass
    class ActionItemUpdateRequest(_DataclassBase):  # type: ignore[no-redef]
        title: Optional[str] = None
        owner: Optional[str] = None
        due_date: Optional[str] = None
        priority: Optional[str] = None
        status: Optional[str] = None

    @dataclass
    class ActionItem(_DataclassBase):  # type: ignore[no-redef]
        id: str = ""
        meeting_id: str = ""
        title: str = ""
        owner: str = "unassigned"
        due_date: Optional[str] = None
        priority: str = "medium"
        status: str = "open"
        source_segment_id: Optional[str] = None
        created_at: str = ""

    @dataclass
    class SearchRequest(_DataclassBase):  # type: ignore[no-redef]
        query: str = ""
        limit: int = 10
        meeting_id: Optional[str] = None
        speaker: Optional[str] = None

    @dataclass
    class SearchHit(_DataclassBase):  # type: ignore[no-redef]
        meeting_id: str = ""
        meeting_title: str = ""
        segment_id: str = ""
        speaker: str = ""
        start_ms: int = 0
        snippet: str = ""
        score: float = 0.0

    @dataclass
    class SearchResponse(_DataclassBase):  # type: ignore[no-redef]
        query: str = ""
        hits: List[SearchHit] = field(default_factory=list)
        total: int = 0

    @dataclass
    class IntegrationConfig(_DataclassBase):  # type: ignore[no-redef]
        name: str = ""
        kind: str = ""
        enabled: bool = True
        endpoint_url: Optional[str] = None
        channel: Optional[str] = None
        events: List[str] = field(default_factory=lambda: ["summary.created", "action.created"])

    @dataclass
    class IntegrationResponse(_DataclassBase):  # type: ignore[no-redef]
        id: str = ""
        name: str = ""
        kind: str = ""
        enabled: bool = True
        endpoint_url: Optional[str] = None
        channel: Optional[str] = None
        events: List[str] = field(default_factory=list)
        created_at: str = ""
        last_status: str = "configured"

    @dataclass
    class AuditEvent(_DataclassBase):  # type: ignore[no-redef]
        id: str = ""
        timestamp: str = ""
        action: str = ""
        actor: str = "system"
        resource_type: str = "meeting"
        resource_id: Optional[str] = None
        metadata: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class AuditLogResponse(_DataclassBase):  # type: ignore[no-redef]
        events: List[AuditEvent] = field(default_factory=list)
        total: int = 0


def validate_priority(priority: str) -> str:
    value = priority.strip().lower()
    if value not in VALID_PRIORITIES:
        raise ValueError(f"priority must be one of {VALID_PRIORITIES}")
    return value


def validate_action_status(status: str) -> str:
    value = status.strip().lower()
    if value not in VALID_ACTION_STATUSES:
        raise ValueError(f"status must be one of {VALID_ACTION_STATUSES}")
    return value


def validate_integration_kind(kind: str) -> str:
    value = kind.strip().lower()
    if value not in VALID_INTEGRATION_KINDS:
        raise ValueError(f"kind must be one of {VALID_INTEGRATION_KINDS}")
    return value


def validate_export_format(fmt: str) -> str:
    value = fmt.strip().lower()
    if value not in VALID_EXPORT_FORMATS:
        raise ValueError(f"format must be one of {VALID_EXPORT_FORMATS}")
    return value
