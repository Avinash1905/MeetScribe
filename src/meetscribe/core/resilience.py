"""Retry policies with exponential backoff and a thread-safe circuit breaker."""

from __future__ import annotations

import functools
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import ParamSpec, TypeVar

from meetscribe.core.exceptions import (
    CircuitOpenError,
    RetryExhaustedError,
    is_retryable,
)

P = ParamSpec("P")
R = TypeVar("R")


class CircuitState(str, Enum):
    """Lifecycle states of a :class:`CircuitBreaker`."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Configuration governing retry attempts and exponential backoff timing."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 10.0
    backoff_multiplier: float = 2.0
    jitter_ratio: float = 0.2

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay_seconds < 0.0:
            raise ValueError("base_delay_seconds cannot be negative")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds must be >= base_delay_seconds")
        if self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be >= 1.0")
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise ValueError("jitter_ratio must be in [0.0, 1.0]")

    def compute_delay(self, attempt: int, *, rng: random.Random | None = None) -> float:
        """Compute delay before the next retry after failed ``attempt`` (1-indexed)."""
        exp = self.base_delay_seconds * (self.backoff_multiplier ** max(0, attempt - 1))
        capped = min(exp, self.max_delay_seconds)
        if self.jitter_ratio == 0.0 or capped == 0.0:
            return capped
        generator = rng or random
        spread = capped * self.jitter_ratio
        return max(0.0, capped + generator.uniform(-spread, spread))


def execute_with_retry(
    func: Callable[[], R],
    *,
    policy: RetryPolicy | None = None,
    retry_if: Callable[[BaseException], bool] = is_retryable,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    rng: random.Random | None = None,
) -> R:
    """Execute ``func`` with retries until success or exhaustion."""
    cfg = policy or RetryPolicy()
    last_error: BaseException | None = None

    for attempt in range(1, cfg.max_attempts + 1):
        try:
            return func()
        except BaseException as exc:
            last_error = exc
            if attempt >= cfg.max_attempts or not retry_if(exc):
                if attempt >= cfg.max_attempts and retry_if(exc):
                    raise RetryExhaustedError(
                        f"Operation failed after {attempt} attempt(s): {exc}",
                        attempts=attempt,
                        last_error=exc,
                    ) from exc
                raise
            delay = cfg.compute_delay(attempt, rng=rng)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            if delay > 0.0:
                sleep_fn(delay)

    raise RetryExhaustedError(
        "Operation exhausted all retry attempts",
        attempts=cfg.max_attempts,
        last_error=last_error,
    )


def retry(
    policy: RetryPolicy | None = None,
    *,
    retry_if: Callable[[BaseException], bool] = is_retryable,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator wrapping a callable with :func:`execute_with_retry`."""

    def _decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def _wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            return execute_with_retry(
                lambda: func(*args, **kwargs),
                policy=policy,
                retry_if=retry_if,
                sleep_fn=sleep_fn,
            )

        return _wrapped

    return _decorator


class CircuitBreaker:
    """Thread-safe circuit breaker guarding flaky external dependencies."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if recovery_timeout_seconds <= 0.0:
            raise ValueError("recovery_timeout_seconds must be positive")
        if half_open_max_calls < 1:
            raise ValueError("half_open_max_calls must be at least 1")
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0

    @property
    def state(self) -> CircuitState:
        """Return the effective current state, transitioning OPEN -> HALF_OPEN when elapsed."""
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    @property
    def failure_count(self) -> int:
        """Return consecutive failure count in the current cycle."""
        with self._lock:
            return self._failure_count

    def _maybe_transition_to_half_open(self) -> None:
        if (
            self._state is CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.recovery_timeout_seconds
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_in_flight = 0

    def _before_call(self) -> bool:
        with self._lock:
            self._maybe_transition_to_half_open()
            if self._state is CircuitState.OPEN:
                raise CircuitOpenError(
                    f"Circuit breaker '{self.name}' is OPEN",
                    context={"breaker": self.name},
                )
            if self._state is CircuitState.HALF_OPEN:
                if self._half_open_in_flight >= self.half_open_max_calls:
                    raise CircuitOpenError(
                        f"Circuit breaker '{self.name}' HALF_OPEN probe limit reached",
                        context={"breaker": self.name},
                    )
                self._half_open_in_flight += 1
                return True
            return False

    def _on_success(self, is_probe: bool) -> None:
        with self._lock:
            if is_probe:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._failure_count = 0
            self._opened_at = None
            self._state = CircuitState.CLOSED

    def _on_failure(self, is_probe: bool) -> None:
        with self._lock:
            if is_probe:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._failure_count += 1
                return
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()

    def call(self, func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        """Execute ``func`` guarded by the circuit breaker state machine."""
        is_probe = self._before_call()
        try:
            result = func(*args, **kwargs)
        except BaseException:
            self._on_failure(is_probe)
            raise
        self._on_success(is_probe)
        return result

    def reset(self) -> None:
        """Force the breaker back to CLOSED with zero failure count."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = 0
