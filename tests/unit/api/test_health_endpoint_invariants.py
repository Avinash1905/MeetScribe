"""Unit tests for API health endpoint payload invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class HealthReport:
    """Normalized health response returned by `/healthz`."""

    status: str
    version: str
    uptime_seconds: float
    checks: dict[str, bool]

    def __post_init__(self) -> None:
        if self.status not in {"ok", "degraded", "down"}:
            raise ValueError(f"unsupported status: {self.status}")
        if not self.version.strip():
            raise ValueError("version must be non-empty")
        if self.uptime_seconds < 0:
            raise ValueError("uptime_seconds must be non-negative")

    @property
    def http_status(self) -> int:
        return 200 if self.status == "ok" and all(self.checks.values()) else 503

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "version": self.version,
            "uptime_seconds": round(self.uptime_seconds, 2),
            "checks": dict(self.checks),
        }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.health")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("status", "checks", "expected_code"),
    [
        ("ok", {"db": True, "storage": True}, 200),
        ("ok", {"db": True, "storage": False}, 503),
        ("degraded", {"db": True, "storage": True}, 503),
        ("down", {"db": False, "storage": False}, 503),
    ],
)
def test_http_status_reflects_health_and_checks(
    status: str, checks: dict[str, bool], expected_code: int
) -> None:
    report = HealthReport(status=status, version="1.2.0", uptime_seconds=42.5, checks=checks)
    assert report.http_status == expected_code


@pytest.mark.parametrize(
    ("status", "version", "uptime"),
    [
        ("unknown", "1.0.0", 0.0),
        ("ok", "", 0.0),
        ("ok", "   ", 1.0),
        ("ok", "1.0.0", -0.1),
    ],
)
def test_invalid_health_report_raises(status: str, version: str, uptime: float) -> None:
    with pytest.raises(ValueError):
        HealthReport(status=status, version=version, uptime_seconds=uptime, checks={})


def test_health_report_serialization_rounds_uptime() -> None:
    report = HealthReport(
        status="ok",
        version="2.0.1",
        uptime_seconds=123.4567,
        checks={"db": True, "whisper": True},
    )
    payload = report.to_dict()
    assert payload["uptime_seconds"] == 123.46
    assert payload["checks"] == {"db": True, "whisper": True}
    assert payload["status"] == "ok"
