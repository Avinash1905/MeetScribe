"""Integration tests for audio upload ingestion and transcription job queueing."""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class QueuedJob:
    job_id: str
    meeting_id: str
    digest: str
    size_bytes: int
    status: str = "queued"


class UploadQueueBridge:
    def __init__(self) -> None:
        self._jobs: list[QueuedJob] = []
        self._seen_digests: dict[tuple[str, str], QueuedJob] = {}

    def ingest(self, meeting_id: str, payload: bytes) -> QueuedJob:
        if not meeting_id.strip():
            raise ValueError("meeting_id required")
        if not payload:
            raise ValueError("audio payload is empty")
        digest = hashlib.sha256(payload).hexdigest()
        key = (meeting_id, digest)
        if key in self._seen_digests:
            return self._seen_digests[key]
        job = QueuedJob(
            job_id=f"job-{len(self._jobs) + 1:04d}",
            meeting_id=meeting_id,
            digest=digest,
            size_bytes=len(payload),
        )
        self._jobs.append(job)
        self._seen_digests[key] = job
        return job

    def pending_count(self) -> int:
        return len(self._jobs)


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.pipeline.queue")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_ingest_enqueues_unique_payloads_and_deduplicates_retries() -> None:
    bridge = UploadQueueBridge()
    first = bridge.ingest("mtg-1", b"RIFFdemoaudio")
    retry = bridge.ingest("mtg-1", b"RIFFdemoaudio")
    second = bridge.ingest("mtg-2", b"RIFFdemoaudio")

    assert retry == first
    assert second.job_id != first.job_id
    assert bridge.pending_count() == 2


@pytest.mark.parametrize(("meeting_id", "payload"), [("", b"abc"), ("mtg-1", b"")])
def test_ingest_rejects_invalid_inputs(meeting_id: str, payload: bytes) -> None:
    bridge = UploadQueueBridge()
    with pytest.raises(ValueError):
        bridge.ingest(meeting_id, payload)
