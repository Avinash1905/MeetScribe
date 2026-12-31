"""Middleware primitives for MeetScribe API.

Core helpers are pure standard library so they can be unit-tested without
FastAPI or Starlette installed. Optional FastAPI/Starlette middleware wiring
is provided via ``register_fastapi_middleware``.
"""

from __future__ import annotations

import hmac
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

try:
    from fastapi import FastAPI, Request, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    HAS_FASTAPI_MIDDLEWARE = True
except ImportError:  # pragma: no cover - exercised when fastapi is absent
    FastAPI = Any  # type: ignore[misc,assignment]
    Request = Any  # type: ignore[misc,assignment]
    Response = Any  # type: ignore[misc,assignment]
    CORSMiddleware = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]
    HAS_FASTAPI_MIDDLEWARE = False


DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


@dataclass
class RequestContext:
    """Metadata attached to each inbound API request."""

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: float = field(default_factory=time.perf_counter)
    method: str = "GET"
    path: str = "/"
    client_ip: str = "127.0.0.1"
    actor: str = "anonymous"
    role: str = "viewer"

    def elapsed_ms(self) -> float:
        """Return elapsed wall time in milliseconds."""
        return round((time.perf_counter() - self.started_at) * 1000.0, 3)

    def to_headers(self) -> Dict[str, str]:
        """Return standard response headers derived from this context."""
        return {
            "X-Request-ID": self.request_id,
            "X-Response-Time-Ms": f"{self.elapsed_ms():.3f}",
        }


class SecurityHeaders:
    """Standard HTTP security headers applied to API responses."""

    DEFAULT_HEADERS: Dict[str, str] = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Permissions-Policy": "camera=(), microphone=(self), geolocation=()",
        "Cache-Control": "no-store",
    }

    def __init__(self, extra: Optional[Mapping[str, str]] = None) -> None:
        self._headers = dict(self.DEFAULT_HEADERS)
        if extra:
            self._headers.update(extra)

    def apply(self, headers: Dict[str, str]) -> Dict[str, str]:
        """Merge security headers into a mutable response header mapping."""
        for key, value in self._headers.items():
            headers.setdefault(key, value)
        return headers

    def as_dict(self) -> Dict[str, str]:
        return dict(self._headers)


class TokenBucketRateLimiter:
    """Thread-safe in-memory token-bucket rate limiter keyed by client identity."""

    def __init__(
        self,
        capacity: int = 60,
        refill_per_second: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if refill_per_second <= 0:
            raise ValueError("refill_per_second must be positive")
        self.capacity = float(capacity)
        self.refill_per_second = float(refill_per_second)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: Dict[str, tuple[float, float]] = {}

    def allow(self, key: str, cost: float = 1.0) -> bool:
        """Consume ``cost`` tokens for ``key``. Returns True if permitted."""
        now = self._clock()
        with self._lock:
            tokens, last_ts = self._buckets.get(key, (self.capacity, now))
            elapsed = max(0.0, now - last_ts)
            tokens = min(self.capacity, tokens + elapsed * self.refill_per_second)
            if tokens < cost:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - cost, now)
            return True

    def remaining(self, key: str) -> float:
        """Inspect approximate remaining tokens for ``key``."""
        now = self._clock()
        with self._lock:
            tokens, last_ts = self._buckets.get(key, (self.capacity, now))
            elapsed = max(0.0, now - last_ts)
            return min(self.capacity, tokens + elapsed * self.refill_per_second)

    def reset(self, key: Optional[str] = None) -> None:
        with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)


class APIKeyValidator:
    """Constant-time API key checker with optional public path allowlist."""

    def __init__(
        self,
        valid_keys: Optional[Iterable[str]] = None,
        public_paths: Sequence[str] = ("/health", "/ready", "/docs", "/openapi.json"),
    ) -> None:
        self._keys: tuple[str, ...] = tuple(k for k in (valid_keys or ()) if k)
        self.public_paths: tuple[str, ...] = tuple(public_paths)

    @property
    def enabled(self) -> bool:
        return bool(self._keys)

    def is_public(self, path: str) -> bool:
        return path in self.public_paths

    def extract_key(self, headers: Mapping[str, str]) -> Optional[str]:
        lowered = {k.lower(): v for k, v in headers.items()}
        if api_key := lowered.get("x-api-key"):
            return api_key.strip()
        auth = lowered.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return None

    def is_authorized(self, path: str, headers: Mapping[str, str]) -> bool:
        if not self.enabled or self.is_public(path):
            return True
        provided = self.extract_key(headers)
        if not provided:
            return False
        return any(hmac.compare_digest(provided, expected) for expected in self._keys)


def build_cors_config(
    allowed_origins: Optional[Sequence[str]] = None,
    allow_credentials: bool = True,
) -> Dict[str, Any]:
    """Return a normalized CORS configuration dictionary."""
    origins: List[str] = list(allowed_origins) if allowed_origins else list(DEFAULT_ALLOWED_ORIGINS)
    return {
        "allow_origins": origins,
        "allow_credentials": allow_credentials,
        "allow_methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        "allow_headers": ["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
        "expose_headers": ["X-Request-ID", "X-Response-Time-Ms"],
    }


def register_fastapi_middleware(
    app: FastAPI,
    *,
    allowed_origins: Optional[Sequence[str]] = None,
    rate_limiter: Optional[TokenBucketRateLimiter] = None,
    api_key_validator: Optional[APIKeyValidator] = None,
    security_headers: Optional[SecurityHeaders] = None,
) -> None:
    """Attach CORS, auth, rate-limiting, request-ID, and security middleware."""
    if not HAS_FASTAPI_MIDDLEWARE:  # pragma: no cover
        raise RuntimeError("fastapi is required to register FastAPI middleware")

    sec_headers = security_headers or SecurityHeaders()
    limiter = rate_limiter or TokenBucketRateLimiter(capacity=120, refill_per_second=2.0)
    validator = api_key_validator or APIKeyValidator()

    app.add_middleware(CORSMiddleware, **build_cors_config(allowed_origins))

    @app.middleware("http")
    async def meetscribe_http_middleware(request: Request, call_next: Callable[..., Any]) -> Response:
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        client_host = request.client.host if getattr(request, "client", None) else "127.0.0.1"
        ctx = RequestContext(
            request_id=req_id,
            method=request.method,
            path=request.url.path,
            client_ip=client_host,
        )
        request.state.context = ctx

        if not validator.is_authorized(ctx.path, dict(request.headers)):
            headers = sec_headers.apply(ctx.to_headers())
            return JSONResponse(
                status_code=401,
                content={"error": "unauthorized", "detail": "Invalid or missing API key", "request_id": ctx.request_id},
                headers=headers,
            )

        if not limiter.allow(ctx.client_ip):
            headers = sec_headers.apply(ctx.to_headers())
            return JSONResponse(
                status_code=429,
                content={"error": "rate_limited", "detail": "Rate limit exceeded", "request_id": ctx.request_id},
                headers=headers,
            )

        response = await call_next(request)
        for key, value in ctx.to_headers().items():
            response.headers[key] = value
        for key, value in sec_headers.as_dict().items():
            response.headers.setdefault(key, value)
        return response
