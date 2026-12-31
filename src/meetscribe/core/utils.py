"""Timecode parsing, duration formatting, and validation utility helpers."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TypeVar

from meetscribe.core.exceptions import ValidationError

T = TypeVar("T")

_TIMECODE_RE = re.compile(
    r"^\s*(?:(?P<hours>\d{1,3}):)?(?P<minutes>\d{1,2}):(?P<seconds>\d{1,2})"
    r"(?:[.,](?P<millis>\d{1,3}))?\s*$"
)
_WHITESPACE_RE = re.compile(r"\s+")
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9]+")


def parse_timecode(value: str) -> float:
    """Parse ``HH:MM:SS.mmm``, ``HH:MM:SS,mmm``, or ``MM:SS.mmm`` into seconds."""
    match = _TIMECODE_RE.match(value)
    if not match:
        raise ValidationError(f"Invalid timecode format: {value!r}")
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    millis_raw = match.group("millis") or "0"
    millis = int(millis_raw.ljust(3, "0"))
    if minutes >= 60 or seconds >= 60:
        raise ValidationError(f"Timecode minutes/seconds out of range: {value!r}")
    return round(hours * 3600 + minutes * 60 + seconds + millis / 1000.0, 6)


def format_timecode(
    seconds: float,
    *,
    decimal_separator: str = ".",
    always_include_hours: bool = True,
) -> str:
    """Format non-negative seconds as a subtitle timestamp string."""
    if seconds < 0.0:
        raise ValidationError(f"Timecode seconds must be non-negative, got {seconds}")
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    if hours > 0 or always_include_hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_separator}{millis:03d}"
    return f"{minutes:02d}:{secs:02d}{decimal_separator}{millis:03d}"


def format_vtt_timecode(seconds: float) -> str:
    """Format seconds as WebVTT timestamp ``HH:MM:SS.mmm``."""
    return format_timecode(seconds, decimal_separator=".", always_include_hours=True)


def format_srt_timecode(seconds: float) -> str:
    """Format seconds as SRT timestamp ``HH:MM:SS,mmm``."""
    return format_timecode(seconds, decimal_separator=",", always_include_hours=True)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as a concise human string (e.g., ``1h 04m 12s``)."""
    if seconds < 0.0:
        raise ValidationError(f"Duration must be non-negative, got {seconds}")
    whole = round(seconds)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into the inclusive interval ``[low, high]``."""
    if low > high:
        raise ValidationError(f"Invalid clamp range: low={low} > high={high}")
    return max(low, min(high, value))


def interval_overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    """Return overlapping duration between two time intervals (0.0 if disjoint)."""
    overlap = min(end_a, end_b) - max(start_a, start_b)
    return max(0.0, round(overlap, 6))


def require_non_empty(value: str, *, field_name: str) -> str:
    """Validate that a string contains non-whitespace characters and return it stripped."""
    stripped = value.strip()
    if not stripped:
        raise ValidationError(f"Field '{field_name}' must be non-empty")
    return stripped


def require_positive(value: float, *, field_name: str) -> float:
    """Validate that a numeric value is strictly greater than zero."""
    if value <= 0.0:
        raise ValidationError(f"Field '{field_name}' must be positive, got {value}")
    return value


def require_file_exists(path: str | Path, *, extensions: Iterable[str] | None = None) -> Path:
    """Validate that ``path`` exists as a file and optionally matches allowed extensions."""
    target = Path(path)
    if not target.exists():
        raise ValidationError(f"File does not exist: {target}")
    if not target.is_file():
        raise ValidationError(f"Path is not a file: {target}")
    if extensions is not None:
        allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
        if target.suffix.lower() not in allowed:
            raise ValidationError(
                f"Unsupported extension '{target.suffix}' for {target} (expected {sorted(allowed)})"
            )
    return target


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace to single spaces and trim edges."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def slugify(text: str, *, fallback: str = "meeting") -> str:
    """Convert arbitrary text into a lowercase hyphenated slug."""
    slug = _SAFE_SLUG_RE.sub("-", text.lower()).strip("-")
    return slug or fallback


def batch_items(items: Sequence[T], batch_size: int) -> list[list[T]]:
    """Split a sequence into contiguous chunks of at most ``batch_size`` elements."""
    if batch_size < 1:
        raise ValidationError(f"batch_size must be >= 1, got {batch_size}")
    return [list(items[idx : idx + batch_size]) for idx in range(0, len(items), batch_size)]


def merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching ``(start, end)`` time intervals."""
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals)
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged
