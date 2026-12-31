"""ASR adapter protocols, request/response models, and base helper class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from meetscribe.core.exceptions import TranscriptionError
from meetscribe.core.models import TranscriptSegment


@dataclass(frozen=True, slots=True)
class WordTimestamp:
    """Word-level timing emitted by an ASR backend."""

    word: str
    start_seconds: float
    end_seconds: float
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.start_seconds < 0.0 or self.end_seconds < self.start_seconds:
            raise ValueError("WordTimestamp range must satisfy 0 <= start <= end")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0.0, 1.0]")


@dataclass(frozen=True, slots=True)
class ASRRequest:
    """Normalized request passed to any :class:`ASRProvider`."""

    audio_path: Path | None = None
    audio_bytes: bytes | None = None
    sample_rate_hz: int = 16000
    language: str | None = "en"
    model: str = "base.en"
    prompt: str | None = None
    diarize: bool = False
    offset_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Ensure either ``audio_path`` or ``audio_bytes`` is supplied with valid parameters."""
        if self.audio_path is None and self.audio_bytes is None:
            raise TranscriptionError("ASRRequest requires either audio_path or audio_bytes")
        if self.sample_rate_hz <= 0:
            raise TranscriptionError(f"Invalid sample_rate_hz: {self.sample_rate_hz}")
        if self.offset_seconds < 0.0:
            raise TranscriptionError(f"offset_seconds must be non-negative: {self.offset_seconds}")


@dataclass(frozen=True, slots=True)
class ASRResult:
    """Structured transcription result returned by an ASR backend."""

    provider: str
    model: str
    language: str
    segments: tuple[TranscriptSegment, ...]
    words: tuple[WordTimestamp, ...] = ()
    latency_ms: float = 0.0
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Concatenate all transcribed segment texts."""
        return " ".join(seg.text.strip() for seg in self.segments if seg.text.strip())

    @property
    def duration_seconds(self) -> float:
        """Total duration covered by transcribed segments."""
        if not self.segments:
            return 0.0
        return round(
            max(s.end_seconds for s in self.segments) - min(s.start_seconds for s in self.segments),
            6,
        )

    def with_offset(self, offset_seconds: float) -> ASRResult:
        """Return a copy with all timestamps shifted by ``offset_seconds``."""
        if offset_seconds == 0.0:
            return self
        shifted_segments = tuple(
            TranscriptSegment(
                segment_id=seg.segment_id,
                speaker_id=seg.speaker_id,
                start_seconds=round(seg.start_seconds + offset_seconds, 6),
                end_seconds=round(seg.end_seconds + offset_seconds, 6),
                text=seg.text,
                confidence=seg.confidence,
                language=seg.language,
                metadata=dict(seg.metadata),
            )
            for seg in self.segments
        )
        shifted_words = tuple(
            WordTimestamp(
                word=w.word,
                start_seconds=round(w.start_seconds + offset_seconds, 6),
                end_seconds=round(w.end_seconds + offset_seconds, 6),
                confidence=w.confidence,
            )
            for w in self.words
        )
        return ASRResult(
            provider=self.provider,
            model=self.model,
            language=self.language,
            segments=shifted_segments,
            words=shifted_words,
            latency_ms=self.latency_ms,
            raw_metadata=dict(self.raw_metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize transcription output as a dictionary."""
        return {
            "provider": self.provider,
            "model": self.model,
            "language": self.language,
            "latency_ms": round(self.latency_ms, 3),
            "duration_seconds": self.duration_seconds,
            "segments": [seg.to_dict() for seg in self.segments],
            "raw_metadata": dict(self.raw_metadata),
        }


@runtime_checkable
class ASRProvider(Protocol):
    """Protocol implemented by all speech-to-text providers."""

    name: str

    def is_available(self) -> bool:
        """Return True if the provider is configured and ready to accept requests."""
        ...

    def transcribe(self, request: ASRRequest) -> ASRResult:
        """Transcribe audio described by ``request`` into an :class:`ASRResult`."""
        ...


class BaseASRProvider(ABC):
    """Abstract helper providing request validation and default availability check."""

    name: str = "base"

    def is_available(self) -> bool:
        """Return True when the provider can currently process requests."""
        return True

    def transcribe(self, request: ASRRequest) -> ASRResult:
        """Validate ``request`` and delegate to :meth:`_transcribe_impl`."""
        request.validate()
        result = self._transcribe_impl(request)
        if request.offset_seconds > 0.0:
            return result.with_offset(request.offset_seconds)
        return result

    @abstractmethod
    def _transcribe_impl(self, request: ASRRequest) -> ASRResult:
        """Provider-specific transcription implementation."""

    @staticmethod
    def build_segments(
        raw_items: Sequence[dict[str, Any]],
        *,
        prefix: str = "seg",
        default_language: str = "en",
    ) -> tuple[TranscriptSegment, ...]:
        """Convert loose provider segment dicts into validated :class:`TranscriptSegment` objects."""
        segments: list[TranscriptSegment] = []
        for idx, item in enumerate(raw_items, start=1):
            start = max(0.0, float(item.get("start", item.get("start_seconds", 0.0))))
            end = max(start, float(item.get("end", item.get("end_seconds", start))))
            speaker = str(item.get("speaker") or item.get("speaker_id") or "speaker-1")
            text = str(item.get("text") or "").strip()
            confidence = item.get("confidence")
            segments.append(
                TranscriptSegment(
                    segment_id=f"{prefix}-{idx:04d}",
                    speaker_id=speaker,
                    start_seconds=start,
                    end_seconds=end,
                    text=text,
                    confidence=float(confidence) if confidence is not None else None,
                    language=str(item.get("language") or default_language),
                )
            )
        return tuple(segments)
