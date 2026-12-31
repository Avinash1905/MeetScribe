"""Structured logging with correlation IDs and sensitive-field redaction."""

from __future__ import annotations

import json
import logging
import sys
import uuid
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from meetscribe.core.config import LoggingSettings

_CORRELATION_ID: ContextVar[str | None] = ContextVar("meetscribe_correlation_id", default=None)
_MEETING_ID: ContextVar[str | None] = ContextVar("meetscribe_meeting_id", default=None)
_EXTRA_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar("meetscribe_extra_ctx", default=None)

_STANDARD_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def get_correlation_id() -> str | None:
    """Return the active correlation ID for the current execution context."""
    return _CORRELATION_ID.get()


def get_context() -> dict[str, Any]:
    """Return a snapshot of correlation, meeting, and extra context fields."""
    ctx: dict[str, Any] = {}
    corr_id = _CORRELATION_ID.get()
    meeting_id = _MEETING_ID.get()
    extra = _EXTRA_CONTEXT.get()
    if corr_id is not None:
        ctx["correlation_id"] = corr_id
    if meeting_id is not None:
        ctx["meeting_id"] = meeting_id
    if extra:
        ctx.update(extra)
    return ctx


@contextmanager
def correlation_context(
    correlation_id: str | None = None,
    *,
    meeting_id: str | None = None,
    **fields: Any,
) -> Generator[str, None, None]:
    """Bind correlation metadata for the duration of a ``with`` block."""
    cid = correlation_id or uuid.uuid4().hex
    tok_cid = _CORRELATION_ID.set(cid)
    tok_mid = _MEETING_ID.set(meeting_id) if meeting_id is not None else None
    merged = dict(_EXTRA_CONTEXT.get() or {})
    merged.update(fields)
    tok_extra = _EXTRA_CONTEXT.set(merged)
    try:
        yield cid
    finally:
        _CORRELATION_ID.reset(tok_cid)
        if tok_mid is not None:
            _MEETING_ID.reset(tok_mid)
        _EXTRA_CONTEXT.reset(tok_extra)


def redact_sensitive(
    value: Any,
    redact_keys: frozenset[str],
    *,
    replacement: str = "***REDACTED***",
) -> Any:
    """Recursively mask dictionary entries whose keys match ``redact_keys``."""
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if any(secret in key_str.lower() for secret in redact_keys):
                cleaned[key_str] = replacement
            else:
                cleaned[key_str] = redact_sensitive(item, redact_keys, replacement=replacement)
        return cleaned
    if isinstance(value, list):
        return [redact_sensitive(item, redact_keys, replacement=replacement) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_sensitive(item, redact_keys, replacement=replacement) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class LogEvent:
    """Structured representation of a single formatted log record."""

    level: str
    logger: str
    message: str
    timestamp: str | None
    fields: dict[str, Any]

    def to_json(self) -> str:
        """Render the event as a compact JSON line."""
        payload: dict[str, Any] = {}
        if self.timestamp is not None:
            payload["timestamp"] = self.timestamp
        payload["level"] = self.level
        payload["logger"] = self.logger
        payload["message"] = self.message
        payload.update(self.fields)
        return json.dumps(payload, default=str, ensure_ascii=False)

    def to_text(self) -> str:
        """Render the event as a concise human-readable line."""
        parts: list[str] = []
        if self.timestamp is not None:
            parts.append(self.timestamp)
        parts.append(f"[{self.level}]")
        parts.append(self.logger + ":")
        parts.append(self.message)
        if self.fields:
            kv = " ".join(f"{k}={v!r}" for k, v in sorted(self.fields.items()))
            parts.append(f"| {kv}")
        return " ".join(parts)


class StructuredFormatter(logging.Formatter):
    """Logging formatter emitting either JSON lines or structured text."""

    def __init__(
        self,
        *,
        fmt_mode: str = "json",
        include_timestamp: bool = True,
        redact_keys: tuple[str, ...] = ("api_key", "token", "authorization", "secret"),
    ) -> None:
        super().__init__()
        self.fmt_mode = fmt_mode
        self.include_timestamp = include_timestamp
        self.redact_keys = frozenset(k.lower() for k in redact_keys)

    def build_event(self, record: logging.LogRecord) -> LogEvent:
        """Convert a standard :class:`logging.LogRecord` into a :class:`LogEvent`."""
        fields = get_context()
        for key, value in record.__dict__.items():
            if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_"):
                fields[key] = value
        if record.exc_info:
            fields["exception"] = self.formatException(record.exc_info)
        sanitized = redact_sensitive(fields, self.redact_keys)
        timestamp = (
            datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
            if self.include_timestamp
            else None
        )
        return LogEvent(
            level=record.levelname,
            logger=record.name,
            message=record.getMessage(),
            timestamp=timestamp,
            fields=sanitized,
        )

    def format(self, record: logging.LogRecord) -> str:
        event = self.build_event(record)
        return event.to_json() if self.fmt_mode == "json" else event.to_text()


def configure_logging(
    settings: LoggingSettings | None = None,
    *,
    logger_name: str = "meetscribe",
    stream: Any = None,
) -> logging.Logger:
    """Configure and return a MeetScribe logger using structured formatting."""
    cfg = settings or LoggingSettings()
    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, cfg.level))
    logger.handlers.clear()
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(
        StructuredFormatter(
            fmt_mode=cfg.fmt,
            include_timestamp=cfg.include_timestamp,
            redact_keys=cfg.redact_keys,
        )
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced MeetScribe child logger."""
    if name.startswith("meetscribe"):
        return logging.getLogger(name)
    return logging.getLogger(f"meetscribe.{name}")
