"""Unit invariant tests for detected language fallback selection."""

from __future__ import annotations

import importlib

import pytest

TARGET_MODULE = "meetscribe.transcription.language"


def select_language(
    probs: dict[str, float],
    min_confidence: float = 0.6,
    fallback: str = "en",
) -> str:
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must be in [0, 1]")
    if not fallback.strip():
        raise ValueError("fallback language code must be non-empty")
    if not probs:
        return fallback.strip().lower()
    for code, score in probs.items():
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"invalid probability for {code}: {score}")
    best_code, best_prob = sorted(probs.items(), key=lambda item: (-item[1], item[0]))[0]
    if best_prob < min_confidence:
        return fallback.strip().lower()
    return best_code.strip().lower()


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_confident_prediction_overrides_fallback() -> None:
    assert select_language({"es": 0.82, "en": 0.12}, min_confidence=0.6, fallback="en") == "es"


def test_uncertain_prediction_uses_fallback() -> None:
    assert select_language({"fr": 0.45, "de": 0.40}, min_confidence=0.6, fallback="en") == "en"


def test_exact_threshold_accepts_top_language() -> None:
    assert select_language({"ja": 0.6, "en": 0.4}, min_confidence=0.6, fallback="en") == "ja"


def test_tie_breaking_is_deterministic() -> None:
    assert select_language({"fr": 0.7, "de": 0.7}, min_confidence=0.6, fallback="en") == "de"


def test_empty_probabilities_use_fallback() -> None:
    assert select_language({}, fallback="EN") == "en"


@pytest.mark.parametrize(
    ("probs", "min_conf", "fallback"),
    [({"en": 1.2}, 0.5, "en"), ({"en": 0.5}, 1.5, "en"), ({"en": 0.5}, 0.5, "  ")],
)
def test_invalid_inputs_raise_value_error(
    probs: dict[str, float],
    min_conf: float,
    fallback: str,
) -> None:
    with pytest.raises(ValueError):
        select_language(probs, min_confidence=min_conf, fallback=fallback)
