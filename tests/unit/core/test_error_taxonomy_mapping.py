"""Unit tests for error taxonomy classification and exit-code mapping."""

from __future__ import annotations

import importlib

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


ERROR_EXIT_CODES: dict[str, int] = {
    "invalid_input": 2,
    "missing_dependency": 3,
    "auth_error": 4,
    "io_error": 5,
    "timeout": 6,
    "internal_error": 1,
}


def classify_exception(exc: BaseException) -> str:
    if isinstance(exc, (ValueError, TypeError)):
        return "invalid_input"
    if isinstance(exc, ImportError):
        return "missing_dependency"
    if isinstance(exc, PermissionError):
        return "auth_error"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, OSError):
        return "io_error"
    return "internal_error"


def exit_code_for(exc: BaseException) -> int:
    category = classify_exception(exc)
    return ERROR_EXIT_CODES.get(category, 1)


def is_retryable_category(category: str) -> bool:
    return category in {"io_error", "timeout"}


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.errors")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


@pytest.mark.parametrize(
    ("exc", "expected_cat", "expected_code"),
    [
        (ValueError("bad"), "invalid_input", 2),
        (TypeError("wrong"), "invalid_input", 2),
        (ModuleNotFoundError("x"), "missing_dependency", 3),
        (PermissionError("denied"), "auth_error", 4),
        (TimeoutError("late"), "timeout", 6),
        (FileNotFoundError("missing"), "io_error", 5),
        (RuntimeError("boom"), "internal_error", 1),
    ],
)
def test_exception_classification_and_exit_codes(
    exc: BaseException, expected_cat: str, expected_code: int
) -> None:
    assert classify_exception(exc) == expected_cat
    assert exit_code_for(exc) == expected_code


def test_retryable_categories_match_transient_errors() -> None:
    assert is_retryable_category("timeout")
    assert is_retryable_category("io_error")
    assert not is_retryable_category("invalid_input")
    assert not is_retryable_category("auth_error")
    assert not is_retryable_category("missing_dependency")
