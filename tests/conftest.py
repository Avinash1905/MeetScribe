"""Shared pytest fixtures for the MeetScribe test suite."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from meetscribe.api.app import MeetScribeStore, create_app  # noqa: E402
from meetscribe.api.client import MeetScribeClient  # noqa: E402

SAMPLE_TRANSCRIPT = (
    "Alice: Welcome to the Q4 architecture review. Today we finalize the search migration.\n"
    "Bob: I agree with moving to hybrid BM25 and vector retrieval.\n"
    "Alice: Decision approved. Bob will draft the rollout checklist by Friday.\n"
    "Carol: I will update the deployment runbook and add latency alerts.\n"
)


@pytest.fixture
def store() -> MeetScribeStore:
    return MeetScribeStore()


@pytest.fixture
def sample_transcript() -> str:
    return SAMPLE_TRANSCRIPT


@pytest.fixture
def client(store: MeetScribeStore) -> MeetScribeClient:
    return MeetScribeClient(store=store)


@pytest.fixture
def populated_store(store: MeetScribeStore, sample_transcript: str) -> tuple[MeetScribeStore, str]:
    c = MeetScribeClient(store=store)
    meeting = c.create_meeting(
        "Q4 Architecture Review",
        participants=["Alice", "Bob", "Carol"],
        tags=["eng", "arch"],
    )
    mid = meeting["id"]
    c.upload_audio(mid, "q4_review.wav", size_bytes=4096, transcript_text=sample_transcript)
    return store, mid


@pytest.fixture
def app(store: MeetScribeStore) -> Any:
    return create_app(store=store)


@pytest.fixture
def try_import() -> Callable[[str], Optional[Any]]:
    def _loader(module_name: str) -> Optional[Any]:
        try:
            return importlib.import_module(module_name)
        except ImportError:
            return None

    return _loader
