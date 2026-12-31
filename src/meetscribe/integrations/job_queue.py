"""Async priority job queue with exponential-backoff retries and dead-letter queue."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import heapq
import time
from typing import Any, Awaitable, Callable, Mapping
import uuid

from meetscribe.integrations.base import RetryPolicy

JobHandler = Callable[[Mapping[str, Any]], Awaitable[Any]]


class JobStatus(str, Enum):
    """Lifecycle states for queued integration jobs."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    RETRY_SCHEDULED = "retry_scheduled"
    DEAD_LETTER = "dead_letter"


@dataclass(slots=True)
class Job:
    """Unit of asynchronous work executed by `AsyncJobQueue`."""

    job_id: str
    job_type: str
    payload: dict[str, Any]
    priority: int = 10
    run_at: float = field(default_factory=time.monotonic)
    attempts: int = 0
    status: JobStatus = JobStatus.QUEUED
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    idempotency_key: str | None = None
    last_error: str = ""
    result: Any = None
    created_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None


class AsyncJobQueue:
    """In-memory asyncio priority queue supporting retries and dead-lettering."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._handlers: dict[str, JobHandler] = {}
        self._jobs: dict[str, Job] = {}
        self._idempotency_index: dict[str, str] = {}
        self._heap: list[tuple[float, int, int, str]] = []
        self._seq = 0
        self._dead_letters: list[str] = []

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        """Bind an async handler coroutine to `job_type`."""
        if not job_type:
            raise ValueError("job_type cannot be empty")
        self._handlers[job_type] = handler

    def enqueue(
        self,
        job_type: str,
        payload: Mapping[str, Any],
        priority: int = 10,
        delay_seconds: float = 0.0,
        retry_policy: RetryPolicy | None = None,
        idempotency_key: str | None = None,
    ) -> Job:
        """Schedule a job for execution; deduplicates when `idempotency_key` matches."""
        if idempotency_key and idempotency_key in self._idempotency_index:
            return self._jobs[self._idempotency_index[idempotency_key]]

        now = self._clock()
        job = Job(
            job_id=f"job_{uuid.uuid4().hex[:12]}",
            job_type=job_type,
            payload=dict(payload),
            priority=priority,
            run_at=now + max(0.0, delay_seconds),
            retry_policy=retry_policy or RetryPolicy(),
            idempotency_key=idempotency_key,
            created_at=now,
        )
        self._jobs[job.job_id] = job
        if idempotency_key:
            self._idempotency_index[idempotency_key] = job.job_id
        self._push(job)
        return job

    def _push(self, job: Job) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (job.run_at, job.priority, self._seq, job.job_id))

    def get(self, job_id: str) -> Job | None:
        """Retrieve a job record by ID."""
        return self._jobs.get(job_id)

    def _pop_due_job(self) -> Job | None:
        if not self._heap:
            return None
        now = self._clock()
        run_at, _, _, job_id = self._heap[0]
        if run_at > now:
            return None
        heapq.heappop(self._heap)
        return self._jobs[job_id]

    async def process_one(self) -> Job | None:
        """Pop and execute the next ready job, scheduling a retry on failure."""
        job = self._pop_due_job()
        if job is None:
            return None

        handler = self._handlers.get(job.job_type)
        job.attempts += 1
        job.status = JobStatus.RUNNING

        if handler is None:
            self._mark_failure(job, f"No handler registered for job_type={job.job_type!r}", retryable=False)
            return job

        try:
            job.result = await handler(job.payload)
            job.status = JobStatus.SUCCEEDED
            job.last_error = ""
            job.finished_at = self._clock()
        except Exception as exc:
            self._mark_failure(job, str(exc), retryable=True)
        return job

    def _mark_failure(self, job: Job, error: str, retryable: bool) -> None:
        job.last_error = error
        if retryable and job.attempts < job.retry_policy.max_attempts:
            delay = job.retry_policy.delay_for_attempt(job.attempts)
            job.status = JobStatus.RETRY_SCHEDULED
            job.run_at = self._clock() + delay
            self._push(job)
            return
        job.status = JobStatus.DEAD_LETTER
        job.finished_at = self._clock()
        self._dead_letters.append(job.job_id)

    async def run_until_empty(self, poll_interval: float = 0.01) -> int:
        """Drain all queued and delayed jobs until none remain."""
        processed = 0
        while self._heap:
            job = await self.process_one()
            if job is not None:
                processed += 1
                continue
            wait = max(0.0, self._heap[0][0] - self._clock())
            await asyncio.sleep(min(wait, poll_interval))
        return processed

    def dead_letters(self) -> list[Job]:
        """Return all jobs currently in the dead-letter queue."""
        return [self._jobs[jid] for jid in self._dead_letters]

    def requeue_dead_letter(self, job_id: str) -> Job:
        """Reset attempts and move a dead-lettered job back onto the queue."""
        if job_id not in self._dead_letters:
            raise KeyError(f"Job {job_id!r} is not in dead-letter queue")
        self._dead_letters.remove(job_id)
        job = self._jobs[job_id]
        job.attempts = 0
        job.status = JobStatus.QUEUED
        job.last_error = ""
        job.finished_at = None
        job.run_at = self._clock()
        self._push(job)
        return job

    def stats(self) -> dict[str, int]:
        """Return job counts grouped by lifecycle status."""
        counts = {status.value: 0 for status in JobStatus}
        for job in self._jobs.values():
            counts[job.status.value] += 1
        counts["pending_in_heap"] = len(self._heap)
        return counts
