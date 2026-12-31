"""Protocols and value objects for audio and transcript loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from meetscribe.core.exceptions import AudioFormatError, TranscriptParseError
from meetscribe.core.models import Meeting
from meetscribe.core.registry import PluginRegistry


@dataclass(frozen=True, slots=True)
class AudioMetadata:
    """Technical metadata describing a decoded PCM audio stream."""

    sample_rate_hz: int
    channels: int
    sample_width_bytes: int
    frame_count: int
    duration_seconds: float
    format_name: str = "wav"
    source_path: str | None = None

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if self.channels < 1:
            raise ValueError("channels must be >= 1")
        if self.sample_width_bytes not in {1, 2, 3, 4}:
            raise ValueError("sample_width_bytes must be 1, 2, 3, or 4")
        if self.frame_count < 0:
            raise ValueError("frame_count cannot be negative")
        if self.duration_seconds < 0.0:
            raise ValueError("duration_seconds cannot be negative")

    @property
    def bit_depth(self) -> int:
        """Bits per sample."""
        return self.sample_width_bytes * 8

    def to_dict(self) -> dict[str, Any]:
        """Serialize audio metadata to a dictionary."""
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "sample_width_bytes": self.sample_width_bytes,
            "bit_depth": self.bit_depth,
            "frame_count": self.frame_count,
            "duration_seconds": round(self.duration_seconds, 6),
            "format_name": self.format_name,
            "source_path": self.source_path,
        }


@dataclass(frozen=True, slots=True)
class EnergyFrame:
    """Short-time RMS and peak energy metrics for a fixed audio frame."""

    index: int
    start_seconds: float
    end_seconds: float
    rms: float
    peak: float
    zcr: float = 0.0

    @property
    def duration_seconds(self) -> float:
        """Frame duration in seconds."""
        return round(self.end_seconds - self.start_seconds, 6)


@dataclass(frozen=True, slots=True)
class AudioBuffer:
    """In-memory normalized mono PCM samples paired with technical metadata."""

    metadata: AudioMetadata
    samples: tuple[float, ...]
    frames: tuple[EnergyFrame, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def sample_count(self) -> int:
        """Number of mono normalized samples stored."""
        return len(self.samples)

    @property
    def is_empty(self) -> bool:
        """Return True if no samples are present."""
        return len(self.samples) == 0


@runtime_checkable
class AudioLoader(Protocol):
    """Protocol implemented by binary audio container loaders."""

    supported_extensions: tuple[str, ...]

    def can_load(self, path: Path) -> bool:
        """Return True if this loader supports the given path."""
        ...

    def load(self, path: Path) -> AudioBuffer:
        """Decode audio from ``path`` into a normalized :class:`AudioBuffer`."""
        ...


@runtime_checkable
class TranscriptLoader(Protocol):
    """Protocol implemented by text/structured transcript importers."""

    supported_extensions: tuple[str, ...]

    def can_load(self, path: Path) -> bool:
        """Return True if this loader supports the given path."""
        ...

    def load(self, path: Path, *, title: str | None = None) -> Meeting:
        """Parse a transcript file into a :class:`Meeting` aggregate."""
        ...


class LoaderRegistry:
    """Dispatch registry mapping file extensions to audio and transcript loaders."""

    def __init__(self) -> None:
        self._audio: PluginRegistry[AudioLoader] = PluginRegistry("audio_loaders")
        self._transcripts: PluginRegistry[TranscriptLoader] = PluginRegistry("transcript_loaders")

    def register_audio(self, loader: AudioLoader, *, override: bool = False) -> None:
        """Register an audio loader for each of its declared extensions."""
        for ext in loader.supported_extensions:
            self._audio.register(ext.lower().lstrip("."), loader, override=override)

    def register_transcript(self, loader: TranscriptLoader, *, override: bool = False) -> None:
        """Register a transcript loader for each of its declared extensions."""
        for ext in loader.supported_extensions:
            self._transcripts.register(ext.lower().lstrip("."), loader, override=override)

    def get_audio_loader(self, path: str | Path) -> AudioLoader:
        """Resolve an :class:`AudioLoader` matching the suffix of ``path``."""
        ext = Path(path).suffix.lower().lstrip(".")
        if ext not in self._audio:
            raise AudioFormatError(
                f"No audio loader registered for extension '.{ext}'",
                context={"extension": ext, "available": self._audio.names()},
            )
        return self._audio.get(ext)

    def get_transcript_loader(self, path: str | Path) -> TranscriptLoader:
        """Resolve a :class:`TranscriptLoader` matching the suffix of ``path``."""
        ext = Path(path).suffix.lower().lstrip(".")
        if ext not in self._transcripts:
            raise TranscriptParseError(
                f"No transcript loader registered for extension '.{ext}'",
                format_name=ext or None,
                context={"available": self._transcripts.names()},
            )
        return self._transcripts.get(ext)

    def supported_audio_extensions(self) -> list[str]:
        """Return sorted supported audio extensions with leading dots."""
        return [f".{ext}" for ext in self._audio.names()]

    def supported_transcript_extensions(self) -> list[str]:
        """Return sorted supported transcript extensions with leading dots."""
        return [f".{ext}" for ext in self._transcripts.names()]
