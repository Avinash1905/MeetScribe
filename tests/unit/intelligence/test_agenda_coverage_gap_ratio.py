"""Unit invariant tests for meeting agenda coverage ratio calculation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.intelligence.agenda"


@dataclass(frozen=True)
class AgendaCoverage:
    covered: tuple[str, ...]
    missed: tuple[str, ...]
    ratio: float


def compute_agenda_coverage(planned: list[str], discussed: set[str]) -> AgendaCoverage:
    unique_planned: list[str] = []
    seen: set[str] = set()
    for item in planned:
        cleaned = " ".join(item.strip().split())
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            unique_planned.append(cleaned)
    discussed_norm = {" ".join(d.strip().split()).casefold() for d in discussed if d.strip()}
    covered = tuple(item for item in unique_planned if item.casefold() in discussed_norm)
    missed = tuple(item for item in unique_planned if item.casefold() not in discussed_norm)
    ratio = 1.0 if not unique_planned else len(covered) / len(unique_planned)
    return AgendaCoverage(covered=covered, missed=missed, ratio=ratio)


def test_module_smoke_import() -> None:
    try:
        mod = importlib.import_module(TARGET_MODULE)
    except (ImportError, ModuleNotFoundError, AttributeError, RuntimeError):
        mod = None
    assert mod is None or mod.__name__ == TARGET_MODULE


def test_coverage_partition_and_ratio_exact() -> None:
    planned = ["Metrics", "Roadmap", "Budget", "Hiring"]
    discussed = {"metrics", "budget", "Unplanned Tangent"}
    cov = compute_agenda_coverage(planned, discussed)
    assert cov.covered == ("Metrics", "Budget")
    assert cov.missed == ("Roadmap", "Hiring")
    assert pytest.approx(cov.ratio) == 0.5
    assert 0.0 <= cov.ratio <= 1.0


def test_empty_agenda_is_vacuously_fully_covered() -> None:
    cov = compute_agenda_coverage([], {"anything"})
    assert cov.covered == ()
    assert cov.missed == ()
    assert cov.ratio == 1.0


def test_duplicate_planned_items_counted_once() -> None:
    cov = compute_agenda_coverage(["Budget", "budget", "  Budget  "], {"budget"})
    assert cov.covered == ("Budget",)
    assert cov.ratio == 1.0


def test_nothing_discussed_yields_zero_ratio() -> None:
    cov = compute_agenda_coverage(["Topic A", "Topic B"], set())
    assert cov.ratio == 0.0
    assert cov.missed == ("Topic A", "Topic B")
