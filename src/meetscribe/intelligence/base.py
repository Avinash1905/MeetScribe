"""Core protocol, schemas, and registry for MeetScribe meeting analyzers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class TranscriptUtterance:
    """Single timestamped speaker turn consumed by meeting analyzers."""

    speaker: str
    text: str
    start: float
    end: float
    confidence: float = 1.0
    utterance_id: str | None = None

    @property
    def duration(self) -> float:
        """Non-negative spoken duration in seconds."""
        return max(0.0, self.end - self.start)

    @property
    def word_count(self) -> int:
        """Whitespace-delimited word count."""
        return len(self.text.split())


@dataclass(frozen=True)
class MeetingMetadata:
    """Contextual metadata accompanying a meeting transcript."""

    meeting_id: str
    title: str
    started_at: str | None = None
    scheduled_duration_minutes: float | None = None
    participants: tuple[str, ...] = ()
    agenda_items: tuple[str, ...] = ()
    language: str = "en"
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return {
            "meeting_id": self.meeting_id,
            "title": self.title,
            "started_at": self.started_at,
            "scheduled_duration_minutes": self.scheduled_duration_minutes,
            "participants": list(self.participants),
            "agenda_items": list(self.agenda_items),
            "language": self.language,
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class AnalysisRequest:
    """Input envelope passed to every `MeetingAnalyzer.analyze` implementation."""

    metadata: MeetingMetadata
    utterances: tuple[TranscriptUtterance, ...]
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Concatenated plain transcript text across all utterances."""
        return "\n".join(f"{u.speaker}: {u.text}" for u in self.utterances)

    @property
    def total_duration_seconds(self) -> float:
        """Elapsed timeline duration covered by the transcript."""
        if not self.utterances:
            return 0.0
        return max(0.0, max(u.end for u in self.utterances) - min(u.start for u in self.utterances))

    @property
    def speakers(self) -> tuple[str, ...]:
        """Unique speakers preserving first-appearance order."""
        seen: dict[str, None] = {}
        for utt in self.utterances:
            seen.setdefault(utt.speaker, None)
        return tuple(seen.keys())


@dataclass(frozen=True)
class AnalysisFinding:
    """Structured finding extracted by an analyzer with provenance timestamps."""

    kind: str
    text: str
    confidence: float = 1.0
    speaker: str | None = None
    start: float | None = None
    end: float | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this finding to a plain dictionary."""
        return {
            "kind": self.kind,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "speaker": self.speaker,
            "start": self.start,
            "end": self.end,
            "attributes": dict(self.attributes),
        }


@dataclass(frozen=True)
class AnalysisResult:
    """Standardized output returned by a `MeetingAnalyzer`."""

    analyzer_name: str
    meeting_id: str
    findings: tuple[AnalysisFinding, ...] = ()
    metrics: Mapping[str, float | int | str] = field(default_factory=dict)
    summary: str = ""
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Serialize result envelope for storage or API responses."""
        return {
            "analyzer_name": self.analyzer_name,
            "meeting_id": self.meeting_id,
            "findings": [f.to_dict() for f in self.findings],
            "metrics": dict(self.metrics),
            "summary": self.summary,
            "generated_at": self.generated_at,
        }


@runtime_checkable
class MeetingAnalyzer(Protocol):
    """Protocol implemented by all pluggable MeetScribe intelligence analyzers."""

    name: str
    version: str

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Analyze a meeting transcript request and return structured findings."""


class AnalyzerRegistry:
    """In-memory registry for discovering and executing meeting analyzers."""

    def __init__(self) -> None:
        self._analyzers: dict[str, MeetingAnalyzer] = {}

    def register(self, analyzer: MeetingAnalyzer, *, overwrite: bool = False) -> None:
        """Register an analyzer instance by its unique `name`."""
        if not isinstance(analyzer, MeetingAnalyzer):
            raise TypeError("Analyzer must satisfy the MeetingAnalyzer protocol.")
        if analyzer.name in self._analyzers and not overwrite:
            raise ValueError(f"Analyzer {analyzer.name!r} is already registered.")
        self._analyzers[analyzer.name] = analyzer

    def unregister(self, name: str) -> None:
        """Remove a registered analyzer by name if present."""
        self._analyzers.pop(name, None)

    def get(self, name: str) -> MeetingAnalyzer:
        """Retrieve a registered analyzer by name."""
        if name not in self._analyzers:
            raise KeyError(f"Analyzer {name!r} is not registered.")
        return self._analyzers[name]

    def list_names(self) -> list[str]:
        """Return registered analyzer names sorted alphabetically."""
        return sorted(self._analyzers.keys())

    def run_all(
        self,
        request: AnalysisRequest,
        *,
        include: Sequence[str] | None = None,
    ) -> dict[str, AnalysisResult]:
        """Execute all (or selected) analyzers sequentially against `request`."""
        targets = list(include) if include is not None else self.list_names()
        return {name: self.get(name).analyze(request) for name in targets}
