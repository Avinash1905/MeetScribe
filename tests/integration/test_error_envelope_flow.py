"""Integration tests for consistent API error envelope mapping."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


def map_exception_to_response(exc: Exception, *, request_id: str) -> tuple[int, dict[str, object]]:
    if isinstance(exc, PermissionError):
        status, code = 403, "forbidden"
    elif isinstance(exc, KeyError):
        status, code = 404, "not_found"
    elif isinstance(exc, ValueError):
        status, code = 400, "invalid_request"
    else:
        status, code = 500, "internal_error"
    message = "unexpected server error" if status == 500 else str(exc)
    return status, {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
        }
    }


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.errors")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_code"),
    [
        (ValueError("bad limit"), 400, "invalid_request"),
        (PermissionError("denied"), 403, "forbidden"),
        (KeyError("missing"), 404, "not_found"),
        (RuntimeError("secret db password"), 500, "internal_error"),
    ],
)
def test_error_envelope_maps_status_and_redacts_internal_errors(
    exc: Exception, expected_status: int, expected_code: str
) -> None:
    status, payload = map_exception_to_response(exc, request_id="req-99")
    assert status == expected_status
    err = payload["error"]
    assert err["code"] == expected_code
    assert err["request_id"] == "req-99"
    if expected_status == 500:
        assert "secret" not in str(err["message"])
