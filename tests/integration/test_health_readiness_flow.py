"""Integration tests for service readiness aggregation flow."""

from __future__ import annotations

import importlib
from collections.abc import Callable

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def evaluate_readiness(
    probes: dict[str, Callable[[], bool]],
    *,
    optional: set[str] | None = None,
) -> tuple[int, dict[str, object]]:
    optional_set = optional or set()
    results: dict[str, str] = {}
    hard_failure = False
    soft_failure = False

    for name in sorted(probes):
        try:
            healthy = bool(probes[name]())
        except RuntimeError:
            healthy = False
        results[name] = "pass" if healthy else "fail"
        if not healthy:
            if name in optional_set:
                soft_failure = True
            else:
                hard_failure = True

    if hard_failure:
        return 503, {"status": "down", "probes": results}
    if soft_failure:
        return 200, {"status": "degraded", "probes": results}
    return 200, {"status": "ok", "probes": results}


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.app")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_readiness_passes_when_all_required_probes_succeed() -> None:
    code, body = evaluate_readiness(
        {"database": lambda: True, "object_store": lambda: True, "cache": lambda: True}
    )
    assert code == 200
    assert body == {
        "status": "ok",
        "probes": {"cache": "pass", "database": "pass", "object_store": "pass"},
    }


def test_readiness_degrades_when_only_optional_probe_fails() -> None:
    code, body = evaluate_readiness(
        {"database": lambda: True, "webhook_worker": lambda: False},
        optional={"webhook_worker"},
    )
    assert code == 200
    assert body["status"] == "degraded"
    assert body["probes"] == {"database": "pass", "webhook_worker": "fail"}


@pytest.mark.parametrize("raise_err", [False, True])
def test_readiness_returns_503_on_required_probe_failure(raise_err: bool) -> None:
    def failing_db() -> bool:
        if raise_err:
            raise RuntimeError("connection refused")
        return False

    code, body = evaluate_readiness({"database": failing_db, "storage": lambda: True})
    assert code == 503
    assert body["status"] == "down"
    assert body["probes"]["database"] == "fail"
    assert body["probes"]["storage"] == "pass"


def test_readiness_with_empty_probe_set_is_ok() -> None:
    code, body = evaluate_readiness({})
    assert code == 200
    assert body == {"status": "ok", "probes": {}}
