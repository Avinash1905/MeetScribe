"""In-memory telemetry metrics (counters, gauges, histograms) and tracing spans."""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

_ACTIVE_SPAN: ContextVar[Span | None] = ContextVar("meetscribe_active_span", default=None)

MetricKey = tuple[str, tuple[tuple[str, str], ...]]


def _make_key(name: str, tags: Mapping[str, str] | None = None) -> MetricKey:
    if not tags:
        return (name, ())
    return (name, tuple(sorted((str(k), str(v)) for k, v in tags.items())))


def _format_percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac


@dataclass(slots=True)
class HistogramSummary:
    """Statistical summary of recorded histogram observations."""

    count: int
    total: float
    min_value: float
    max_value: float
    mean: float
    p50: float
    p95: float
    p99: float

    def to_dict(self) -> dict[str, float | int]:
        """Serialize summary statistics into a dictionary."""
        return {
            "count": self.count,
            "total": round(self.total, 6),
            "min": round(self.min_value, 6),
            "max": round(self.max_value, 6),
            "mean": round(self.mean, 6),
            "p50": round(self.p50, 6),
            "p95": round(self.p95, 6),
            "p99": round(self.p99, 6),
        }


@dataclass(slots=True)
class Span:
    """Lightweight hierarchical tracing span recording timing and attributes."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    start_ns: int = field(default_factory=time.perf_counter_ns)
    end_ns: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error_message: str | None = None

    @property
    def duration_ms(self) -> float:
        """Elapsed wall duration in milliseconds."""
        end = time.perf_counter_ns() if self.end_ns is None else self.end_ns
        return round((end - self.start_ns) / 1_000_000.0, 4)

    def set_attribute(self, key: str, value: Any) -> None:
        """Attach a key/value attribute to the span."""
        self.attributes[key] = value

    def add_event(self, name: str, **attributes: Any) -> None:
        """Record a timestamped annotation within the span."""
        self.events.append(
            {
                "name": name,
                "offset_ms": self.duration_ms,
                "attributes": attributes,
            }
        )

    def mark_error(self, error: BaseException) -> None:
        """Mark the span as failed with error metadata."""
        self.status = "error"
        self.error_message = f"{type(error).__name__}: {error}"

    def finish(self) -> None:
        """Finalize the span end timestamp if not already finished."""
        if self.end_ns is None:
            self.end_ns = time.perf_counter_ns()

    def to_dict(self) -> dict[str, Any]:
        """Serialize span data for inspection or export."""
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error_message,
            "attributes": dict(self.attributes),
            "events": list(self.events),
        }


class MetricsRegistry:
    """Thread-safe collector for counters, gauges, histograms, and spans."""

    def __init__(self, *, max_spans: int = 1000) -> None:
        self._lock = threading.Lock()
        self._counters: dict[MetricKey, float] = defaultdict(float)
        self._gauges: dict[MetricKey, float] = {}
        self._histograms: dict[MetricKey, list[float]] = defaultdict(list)
        self._spans: list[Span] = []
        self._max_spans = max(1, max_spans)

    def inc(self, name: str, value: float = 1.0, tags: Mapping[str, str] | None = None) -> float:
        """Increment a named counter and return its new value."""
        key = _make_key(name, tags)
        with self._lock:
            self._counters[key] += value
            return self._counters[key]

    def set_gauge(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None:
        """Set a named gauge to an absolute value."""
        key = _make_key(name, tags)
        with self._lock:
            self._gauges[key] = value

    def observe(self, name: str, value: float, tags: Mapping[str, str] | None = None) -> None:
        """Record a sample observation into a named histogram."""
        key = _make_key(name, tags)
        with self._lock:
            self._histograms[key].append(float(value))

    def get_counter(self, name: str, tags: Mapping[str, str] | None = None) -> float:
        """Return the current counter value (0.0 if unseen)."""
        with self._lock:
            return self._counters.get(_make_key(name, tags), 0.0)

    def get_gauge(self, name: str, tags: Mapping[str, str] | None = None) -> float | None:
        """Return the current gauge value, or None if unset."""
        with self._lock:
            return self._gauges.get(_make_key(name, tags))

    def summarize_histogram(
        self, name: str, tags: Mapping[str, str] | None = None
    ) -> HistogramSummary | None:
        """Compute summary percentiles for a recorded histogram."""
        with self._lock:
            raw = list(self._histograms.get(_make_key(name, tags), ()))
        if not raw:
            return None
        ordered = sorted(raw)
        total = sum(ordered)
        return HistogramSummary(
            count=len(ordered),
            total=total,
            min_value=ordered[0],
            max_value=ordered[-1],
            mean=total / len(ordered),
            p50=_format_percentile(ordered, 50.0),
            p95=_format_percentile(ordered, 95.0),
            p99=_format_percentile(ordered, 99.0),
        )

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Generator[Span, None, None]:
        """Trace a code block with a nested span and latency observation."""
        parent = _ACTIVE_SPAN.get()
        active = Span(
            name=name,
            trace_id=parent.trace_id if parent else uuid.uuid4().hex,
            span_id=uuid.uuid4().hex[:16],
            parent_span_id=parent.span_id if parent else None,
            attributes=dict(attributes),
        )
        token = _ACTIVE_SPAN.set(active)
        try:
            yield active
        except BaseException as exc:
            active.mark_error(exc)
            raise
        finally:
            active.finish()
            _ACTIVE_SPAN.reset(token)
            self.observe("span.duration_ms", active.duration_ms, tags={"span": name})
            with self._lock:
                self._spans.append(active)
                if len(self._spans) > self._max_spans:
                    del self._spans[: len(self._spans) - self._max_spans]

    def snapshot(self) -> dict[str, Any]:
        """Return a serializable snapshot of all collected metrics and spans."""
        with self._lock:
            counters = {
                f"{name}{dict(tags)}": val for (name, tags), val in self._counters.items()
            }
            gauges = {f"{name}{dict(tags)}": val for (name, tags), val in self._gauges.items()}
            hist_keys = list(self._histograms.keys())
            spans = [span.to_dict() for span in self._spans]
        histograms = {}
        for name, tags in hist_keys:
            summary = self.summarize_histogram(name, dict(tags))
            if summary is not None:
                histograms[f"{name}{dict(tags)}"] = summary.to_dict()
        return {
            "counters": counters,
            "gauges": gauges,
            "histograms": histograms,
            "spans": spans,
        }

    def reset(self) -> None:
        """Clear all recorded metrics and tracing spans."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._spans.clear()


DEFAULT_METRICS = MetricsRegistry()
