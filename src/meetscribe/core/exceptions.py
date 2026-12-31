"""Structured exception hierarchy for MeetScribe."""

from __future__ import annotations

from typing import Any


class MeetScribeError(Exception):
    """Base exception carrying a stable error code and optional context metadata."""

    default_code: str = "MEETSCRIBE_ERROR"
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        context: dict[str, Any] | None = None,
        retryable: bool | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.context: dict[str, Any] = dict(context) if context else {}
        self.retryable = self.retryable if retryable is None else retryable
        if cause is not None:
            self.__cause__ = cause

    def to_dict(self) -> dict[str, Any]:
        """Serialize the exception into a structured diagnostic dictionary."""
        payload: dict[str, Any] = {
            "error": self.__class__.__name__,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.context:
            payload["context"] = dict(self.context)
        if self.__cause__ is not None:
            payload["cause"] = repr(self.__cause__)
        return payload

    def __str__(self) -> str:
        if not self.context:
            return f"[{self.code}] {self.message}"
        details = ", ".join(f"{k}={v!r}" for k, v in sorted(self.context.items()))
        return f"[{self.code}] {self.message} ({details})"


class ConfigurationError(MeetScribeError):
    """Raised when application settings or environment variables are invalid."""

    default_code = "CONFIG_ERROR"


class ValidationError(MeetScribeError):
    """Raised when domain models or inputs fail validation constraints."""

    default_code = "VALIDATION_ERROR"


class AudioError(MeetScribeError):
    """Base class for audio file and signal processing errors."""

    default_code = "AUDIO_ERROR"


class AudioFormatError(AudioError):
    """Raised when an audio container or PCM encoding is unsupported or corrupt."""

    default_code = "AUDIO_FORMAT_ERROR"


class AudioIOError(AudioError):
    """Raised when reading or opening an audio resource fails."""

    default_code = "AUDIO_IO_ERROR"
    retryable = True


class TranscriptParseError(MeetScribeError):
    """Raised when WebVTT, SRT, or JSON transcript payloads cannot be parsed."""

    default_code = "TRANSCRIPT_PARSE_ERROR"

    def __init__(
        self,
        message: str,
        *,
        format_name: str | None = None,
        line_number: int | None = None,
        context: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        merged = dict(context) if context else {}
        if format_name is not None:
            merged["format"] = format_name
        if line_number is not None:
            merged["line"] = line_number
        super().__init__(message, context=merged, cause=cause)
        self.format_name = format_name
        self.line_number = line_number


class TranscriptionError(MeetScribeError):
    """Base error raised during speech-to-text transcription."""

    default_code = "TRANSCRIPTION_ERROR"


class ProviderUnavailableError(TranscriptionError):
    """Raised when an ASR backend is unreachable, rate-limited, or timing out."""

    default_code = "ASR_PROVIDER_UNAVAILABLE"
    retryable = True


class ProviderFallbackExhaustedError(TranscriptionError):
    """Raised when all configured ASR providers fail in sequence."""

    default_code = "ASR_FALLBACK_EXHAUSTED"

    def __init__(
        self,
        message: str,
        *,
        attempts: list[dict[str, Any]] | None = None,
    ) -> None:
        self.attempts = list(attempts) if attempts else []
        super().__init__(message, context={"attempt_count": len(self.attempts)})


class DiarizationError(MeetScribeError):
    """Raised when speaker turn smoothing or talk-time analysis fails."""

    default_code = "DIARIZATION_ERROR"


class RegistryError(MeetScribeError):
    """Base class for plugin registry and dependency injection errors."""

    default_code = "REGISTRY_ERROR"


class PluginNotFoundError(RegistryError):
    """Raised when requesting a plugin key that has not been registered."""

    default_code = "PLUGIN_NOT_FOUND"


class DependencyResolutionError(RegistryError):
    """Raised when a DI container cannot resolve a dependency or detects a cycle."""

    default_code = "DI_RESOLUTION_ERROR"


class CacheError(MeetScribeError):
    """Raised when cache serialization or backend operations fail."""

    default_code = "CACHE_ERROR"


class ResilienceError(MeetScribeError):
    """Base class for retry and circuit breaker failures."""

    default_code = "RESILIENCE_ERROR"


class CircuitOpenError(ResilienceError):
    """Raised immediately when invoking a call guarded by an open circuit breaker."""

    default_code = "CIRCUIT_OPEN"
    retryable = True


class RetryExhaustedError(ResilienceError):
    """Raised after exhausting all retry attempts for a transient operation."""

    default_code = "RETRY_EXHAUSTED"

    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        last_error: BaseException | None = None,
    ) -> None:
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(message, context={"attempts": attempts}, cause=last_error)


def is_retryable(error: BaseException) -> bool:
    """Return True if an error represents a transient retryable condition."""
    if isinstance(error, MeetScribeError):
        return error.retryable
    return isinstance(error, (TimeoutError, ConnectionError, OSError))
