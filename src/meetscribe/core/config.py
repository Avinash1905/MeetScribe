"""Typed application settings loaded from environment variables or mappings."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LogFormat = Literal["json", "text"]

_VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_VALID_LOG_FORMATS: frozenset[str] = frozenset({"json", "text"})


def _parse_bool(raw: str | bool | None, default: bool) -> bool:
    """Parse common truthy and falsy string representations."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean setting value: {raw!r}")


def _parse_int(raw: str | int | None, default: int, *, name: str) -> int:
    """Parse an integer configuration value with contextual error reporting."""
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Setting {name!r} must be an integer, got {raw!r}") from exc


def _parse_float(raw: str | float | None, default: float, *, name: str) -> float:
    """Parse a floating-point configuration value with contextual error reporting."""
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Setting {name!r} must be a float, got {raw!r}") from exc


@dataclass(frozen=True, slots=True)
class AudioSettings:
    """Audio ingestion, VAD, and chunking configuration."""

    sample_rate_hz: int = 16000
    channels: int = 1
    frame_duration_ms: int = 30
    vad_energy_threshold: float = 0.015
    min_silence_ms: int = 600
    max_chunk_seconds: float = 300.0
    overlap_seconds: float = 0.5

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if self.channels not in {1, 2}:
            raise ValueError("channels must be 1 (mono) or 2 (stereo)")
        if self.frame_duration_ms not in {10, 20, 30, 40, 50}:
            raise ValueError("frame_duration_ms must be one of 10, 20, 30, 40, 50")
        if not 0.0 < self.vad_energy_threshold < 1.0:
            raise ValueError("vad_energy_threshold must be strictly between 0 and 1")
        if self.min_silence_ms < 100:
            raise ValueError("min_silence_ms must be at least 100")
        if self.max_chunk_seconds <= 0.0:
            raise ValueError("max_chunk_seconds must be positive")
        if self.overlap_seconds < 0.0 or self.overlap_seconds >= self.max_chunk_seconds:
            raise ValueError("overlap_seconds must be non-negative and < max_chunk_seconds")


@dataclass(frozen=True, slots=True)
class TranscriptionSettings:
    """ASR backend and transcript post-processing settings."""

    provider: str = "whisper"
    model: str = "base.en"
    language: str = "en"
    fallback_providers: tuple[str, ...] = ("local_stub",)
    remove_fillers: bool = True
    fix_punctuation: bool = True
    apply_glossary: bool = True
    timeout_seconds: float = 60.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("provider must be non-empty")
        if not self.model.strip():
            raise ValueError("model must be non-empty")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")


@dataclass(frozen=True, slots=True)
class CacheSettings:
    """In-memory LRU and TTL caching configuration."""

    enabled: bool = True
    max_entries: int = 256
    ttl_seconds: float = 3600.0

    def __post_init__(self) -> None:
        if self.max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if self.ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be positive")


@dataclass(frozen=True, slots=True)
class LoggingSettings:
    """Structured logging configuration."""

    level: LogLevel = "INFO"
    fmt: LogFormat = "json"
    include_timestamp: bool = True
    redact_keys: tuple[str, ...] = ("api_key", "token", "authorization", "secret")

    def __post_init__(self) -> None:
        if self.level not in _VALID_LOG_LEVELS:
            raise ValueError(f"Unsupported log level: {self.level!r}")
        if self.fmt not in _VALID_LOG_FORMATS:
            raise ValueError(f"Unsupported log format: {self.fmt!r}")


@dataclass(frozen=True, slots=True)
class MeetScribeSettings:
    """Aggregate immutable configuration root for MeetScribe."""

    environment: str = "development"
    output_dir: Path = field(default_factory=lambda: Path("output"))
    audio: AudioSettings = field(default_factory=AudioSettings)
    transcription: TranscriptionSettings = field(default_factory=TranscriptionSettings)
    cache: CacheSettings = field(default_factory=CacheSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)

    def to_dict(self) -> dict[str, Any]:
        """Convert settings into a serializable nested dictionary."""
        return {
            "environment": self.environment,
            "output_dir": str(self.output_dir),
            "audio": {
                "sample_rate_hz": self.audio.sample_rate_hz,
                "channels": self.audio.channels,
                "frame_duration_ms": self.audio.frame_duration_ms,
                "vad_energy_threshold": self.audio.vad_energy_threshold,
                "min_silence_ms": self.audio.min_silence_ms,
                "max_chunk_seconds": self.audio.max_chunk_seconds,
                "overlap_seconds": self.audio.overlap_seconds,
            },
            "transcription": {
                "provider": self.transcription.provider,
                "model": self.transcription.model,
                "language": self.transcription.language,
                "fallback_providers": list(self.transcription.fallback_providers),
                "remove_fillers": self.transcription.remove_fillers,
                "fix_punctuation": self.transcription.fix_punctuation,
                "apply_glossary": self.transcription.apply_glossary,
                "timeout_seconds": self.transcription.timeout_seconds,
                "max_retries": self.transcription.max_retries,
            },
            "cache": {
                "enabled": self.cache.enabled,
                "max_entries": self.cache.max_entries,
                "ttl_seconds": self.cache.ttl_seconds,
            },
            "logging": {
                "level": self.logging.level,
                "fmt": self.logging.fmt,
                "include_timestamp": self.logging.include_timestamp,
                "redact_keys": list(self.logging.redact_keys),
            },
        }


def load_settings(
    environ: Mapping[str, str] | None = None,
    *,
    prefix: str = "MEETSCRIBE_",
) -> MeetScribeSettings:
    """Build validated :class:`MeetScribeSettings` from environment variables."""
    env = os.environ if environ is None else environ

    def get(key: str) -> str | None:
        return env.get(f"{prefix}{key}")

    fallbacks_raw = get("FALLBACK_PROVIDERS")
    fallbacks = (
        tuple(item.strip() for item in fallbacks_raw.split(",") if item.strip())
        if fallbacks_raw
        else ("local_stub",)
    )
    level_raw = (get("LOG_LEVEL") or "INFO").strip().upper()
    fmt_raw = (get("LOG_FORMAT") or "json").strip().lower()
    if level_raw not in _VALID_LOG_LEVELS:
        raise ValueError(f"Unsupported log level: {level_raw!r}")
    if fmt_raw not in _VALID_LOG_FORMATS:
        raise ValueError(f"Unsupported log format: {fmt_raw!r}")

    return MeetScribeSettings(
        environment=(get("ENV") or "development").strip(),
        output_dir=Path(get("OUTPUT_DIR") or "output"),
        audio=AudioSettings(
            sample_rate_hz=_parse_int(get("SAMPLE_RATE_HZ"), 16000, name="SAMPLE_RATE_HZ"),
            channels=_parse_int(get("CHANNELS"), 1, name="CHANNELS"),
            frame_duration_ms=_parse_int(get("FRAME_DURATION_MS"), 30, name="FRAME_DURATION_MS"),
            vad_energy_threshold=_parse_float(
                get("VAD_ENERGY_THRESHOLD"), 0.015, name="VAD_ENERGY_THRESHOLD"
            ),
            min_silence_ms=_parse_int(get("MIN_SILENCE_MS"), 600, name="MIN_SILENCE_MS"),
            max_chunk_seconds=_parse_float(
                get("MAX_CHUNK_SECONDS"), 300.0, name="MAX_CHUNK_SECONDS"
            ),
            overlap_seconds=_parse_float(get("OVERLAP_SECONDS"), 0.5, name="OVERLAP_SECONDS"),
        ),
        transcription=TranscriptionSettings(
            provider=(get("ASR_PROVIDER") or "whisper").strip(),
            model=(get("ASR_MODEL") or "base.en").strip(),
            language=(get("LANGUAGE") or "en").strip(),
            fallback_providers=fallbacks,
            remove_fillers=_parse_bool(get("REMOVE_FILLERS"), True),
            fix_punctuation=_parse_bool(get("FIX_PUNCTUATION"), True),
            apply_glossary=_parse_bool(get("APPLY_GLOSSARY"), True),
            timeout_seconds=_parse_float(get("ASR_TIMEOUT_SECONDS"), 60.0, name="ASR_TIMEOUT_SECONDS"),
            max_retries=_parse_int(get("ASR_MAX_RETRIES"), 3, name="ASR_MAX_RETRIES"),
        ),
        cache=CacheSettings(
            enabled=_parse_bool(get("CACHE_ENABLED"), True),
            max_entries=_parse_int(get("CACHE_MAX_ENTRIES"), 256, name="CACHE_MAX_ENTRIES"),
            ttl_seconds=_parse_float(get("CACHE_TTL_SECONDS"), 3600.0, name="CACHE_TTL_SECONDS"),
        ),
        logging=LoggingSettings(
            level=level_raw,  # type: ignore[arg-type]
            fmt=fmt_raw,  # type: ignore[arg-type]
            include_timestamp=_parse_bool(get("LOG_TIMESTAMP"), True),
        ),
    )
