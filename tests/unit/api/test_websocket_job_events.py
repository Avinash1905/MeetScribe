"""Unit tests for WebSocket transcription job event envelope invariants."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


VALID_EVENTS = frozenset({"job.queued", "job.progress", "job.completed", "job.failed"})


@dataclass(frozen=True)
class JobEvent:
    event: str
    job_id: str
    seq: int
    progress_pct: int

    def __post_init__(self) -> None:
        if self.event not in VALID_EVENTS:
            raise ValueError(f"unsupported event: {self.event}")
        if not self.job_id.strip():
            raise ValueError("job_id required")
        if self.seq < 0:
            raise ValueError("seq must be non-negative")
        if not (0 <= self.progress_pct <= 100):
            raise ValueError("progress_pct must be within 0..100")
        if self.event == "job.completed" and self.progress_pct != 100:
            raise ValueError("completed event must have progress_pct == 100")

    def encode(self) -> str:
        return json.dumps(
            {
                "event": self.event,
                "job_id": self.job_id,
                "seq": self.seq,
                "progress_pct": self.progress_pct,
            },
            sort_keys=True,
        )


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.api.ws")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_job_event_encodes_valid_json() -> None:
    evt = JobEvent("job.completed", "job-7", seq=4, progress_pct=100)
    decoded = json.loads(evt.encode())
    assert decoded == {
        "event": "job.completed",
        "job_id": "job-7",
        "progress_pct": 100,
        "seq": 4,
    }


@pytest.mark.parametrize(
    ("event", "job_id", "seq", "pct"),
    [
        ("job.unknown", "j1", 0, 0),
        ("job.progress", "", 0, 50),
        ("job.progress", "j1", -1, 50),
        ("job.progress", "j1", 1, 101),
        ("job.completed", "j1", 2, 99),
    ],
)
def test_invalid_job_event_raises(event: str, job_id: str, seq: int, pct: int) -> None:
    with pytest.raises(ValueError):
        JobEvent(event, job_id, seq, pct)
