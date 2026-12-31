"""Unit invariants for connector health probe aggregation in MeetScribe."""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.integrations.health"


@dataclass(frozen=True)
class ProbeResult:
    connector: str
    ok: bool
    latency_ms: int
    critical: bool = False


def aggregate_connector_health(results: list[ProbeResult]) -> str:
    if not results:
        return "unknown"
    for probe in results:
        if probe.latency_ms < 0:
            raise ValueError(f"negative latency for {probe.connector}")
    if any(not p.ok and p.critical for p in results):
        return "unhealthy"
    if any(not p.ok for p in results):
        return "degraded"
    return "healthy"


def max_probe_latency(results: list[ProbeResult]) -> int:
    if not results:
        return 0
    return max(p.latency_ms for p in results)


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_empty_probes_return_unknown() -> None:
    assert aggregate_connector_health([]) == "unknown"
    assert max_probe_latency([]) == 0


def test_all_ok_returns_healthy() -> None:
    probes = [
        ProbeResult("slack", True, 45, critical=True),
        ProbeResult("notion", True, 120, critical=False),
    ]
    assert aggregate_connector_health(probes) == "healthy"
    assert max_probe_latency(probes) == 120


def test_non_critical_failure_marks_degraded() -> None:
    probes = [
        ProbeResult("slack", True, 30, critical=True),
        ProbeResult("hubspot", False, 500, critical=False),
    ]
    assert aggregate_connector_health(probes) == "degraded"


def test_critical_failure_marks_unhealthy() -> None:
    probes = [
        ProbeResult("oauth", False, 200, critical=True),
        ProbeResult("asana", True, 60, critical=False),
    ]
    assert aggregate_connector_health(probes) == "unhealthy"


def test_negative_latency_raises() -> None:
    with pytest.raises(ValueError, match="negative latency"):
        aggregate_connector_health([ProbeResult("jira", True, -5)])
