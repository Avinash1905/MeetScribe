"""Application factory and in-memory state store for MeetScribe API."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

from meetscribe.api.middleware import (
    APIKeyValidator,
    RequestContext,
    SecurityHeaders,
    TokenBucketRateLimiter,
    register_fastapi_middleware,
)

try:
    from fastapi import FastAPI

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - exercised when fastapi is absent
    FastAPI = Any  # type: ignore[misc,assignment]
    HAS_FASTAPI = False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MeetScribeStore:
    """Thread-safe in-memory state backing MeetScribe API routes.

    Suitable for local development, CLI in-process mode, and unit tests.
    """

    meetings: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    transcripts: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    summaries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    action_items: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    integrations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    audit_events: List[Dict[str, Any]] = field(default_factory=list)
    retention_policy: Dict[str, Any] = field(
        default_factory=lambda: {
            "audio_days": 90,
            "transcript_days": 365,
            "audit_log_days": 730,
            "pii_redaction_enabled": True,
        }
    )
    started_at: float = field(default_factory=time.time)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def record_audit(
        self,
        action: str,
        actor: str = "system",
        resource_type: str = "meeting",
        resource_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        event = {
            "id": f"evt_{uuid.uuid4().hex[:12]}",
            "timestamp": utc_now_iso(),
            "action": action,
            "actor": actor,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "metadata": dict(metadata or {}),
        }
        with self._lock:
            self.audit_events.append(event)
        return event

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "meetings_count": len(self.meetings),
                "transcript_segments_count": sum(len(v) for v in self.transcripts.values()),
                "summaries_count": len(self.summaries),
                "action_items_count": len(self.action_items),
                "integrations_count": len(self.integrations),
                "audit_events_count": len(self.audit_events),
                "uptime_seconds": round(max(0.0, time.time() - self.started_at), 3),
            }


@dataclass
class FallbackRoute:
    method: str
    path: str
    handler: Callable[..., Any]


class MeetScribeFallbackApp:
    """Minimal route container returned by ``create_app`` when FastAPI is unavailable."""

    def __init__(
        self,
        title: str,
        version: str,
        store: MeetScribeStore,
        api_key_validator: Optional[APIKeyValidator] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        security_headers: Optional[SecurityHeaders] = None,
    ) -> None:
        self.title = title
        self.version = version
        self.store = store
        self.routes: List[FallbackRoute] = []
        self.api_key_validator = api_key_validator or APIKeyValidator()
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter()
        self.security_headers = security_headers or SecurityHeaders()

    def add_route(self, method: str, path: str, handler: Callable[..., Any]) -> None:
        self.routes.append(FallbackRoute(method=method.upper(), path=path, handler=handler))

    def dispatch(
        self,
        method: str,
        path: str,
        headers: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        req_headers = dict(headers or {})
        ctx = RequestContext(method=method.upper(), path=path)
        if not self.api_key_validator.is_authorized(path, req_headers):
            return {
                "status_code": 401,
                "headers": self.security_headers.apply(ctx.to_headers()),
                "body": {"error": "unauthorized", "request_id": ctx.request_id},
            }
        if not self.rate_limiter.allow(ctx.client_ip):
            return {
                "status_code": 429,
                "headers": self.security_headers.apply(ctx.to_headers()),
                "body": {"error": "rate_limited", "request_id": ctx.request_id},
            }
        for route in self.routes:
            if route.method == method.upper() and route.path == path:
                result = route.handler(**kwargs)
                return {
                    "status_code": 200,
                    "headers": self.security_headers.apply(ctx.to_headers()),
                    "body": result,
                }
        return {
            "status_code": 404,
            "headers": self.security_headers.apply(ctx.to_headers()),
            "body": {"error": "not_found", "path": path, "request_id": ctx.request_id},
        }


def health_payload(version: str = "0.1.0") -> Dict[str, Any]:
    return {"status": "ok", "service": "meetscribe", "version": version, "timestamp": utc_now_iso()}


def readiness_payload(store: MeetScribeStore) -> Dict[str, Any]:
    return {"status": "ready", "stats": store.stats(), "timestamp": utc_now_iso()}


def _mount_optional_routers(app: Any, store: MeetScribeStore, use_fastapi: bool) -> None:
    router_specs = (
        ("meetscribe.api.routes_meetings", "build_meetings_router"),
        ("meetscribe.api.routes_insights", "build_insights_router"),
        ("meetscribe.api.routes_admin", "build_admin_router"),
    )
    for module_name, factory_name in router_specs:
        try:
            module = __import__(module_name, fromlist=[factory_name])
            factory = getattr(module, factory_name, None)
            if factory is None:
                continue
            router = factory(store)
            if use_fastapi and router is not None:
                app.include_router(router)
            elif not use_fastapi and isinstance(router, list):
                for entry in router:
                    app.add_route(entry["method"], entry["path"], entry["handler"])
        except ImportError:
            continue


def create_app(
    *,
    title: str = "MeetScribe API",
    version: str = "0.1.0",
    store: Optional[MeetScribeStore] = None,
    allowed_origins: Optional[Sequence[str]] = None,
    api_keys: Optional[Sequence[str]] = None,
    rate_limit_capacity: int = 120,
    rate_limit_refill_per_sec: float = 2.0,
) -> Any:
    """Create a configured MeetScribe FastAPI application (or stdlib fallback)."""
    app_store = store if store is not None else MeetScribeStore()
    validator = APIKeyValidator(valid_keys=api_keys)
    limiter = TokenBucketRateLimiter(capacity=rate_limit_capacity, refill_per_second=rate_limit_refill_per_sec)
    sec_headers = SecurityHeaders()

    if not HAS_FASTAPI:
        fallback = MeetScribeFallbackApp(
            title=title,
            version=version,
            store=app_store,
            api_key_validator=validator,
            rate_limiter=limiter,
            security_headers=sec_headers,
        )
        fallback.add_route("GET", "/health", lambda: health_payload(version))
        fallback.add_route("GET", "/ready", lambda: readiness_payload(app_store))
        _mount_optional_routers(fallback, app_store, use_fastapi=False)
        return fallback

    app = FastAPI(title=title, version=version, docs_url="/docs", openapi_url="/openapi.json")
    app.state.store = app_store

    register_fastapi_middleware(
        app,
        allowed_origins=allowed_origins,
        rate_limiter=limiter,
        api_key_validator=validator,
        security_headers=sec_headers,
    )

    @app.get("/health", tags=["system"])
    def health() -> Dict[str, Any]:
        return health_payload(version)

    @app.get("/ready", tags=["system"])
    def ready() -> Dict[str, Any]:
        return readiness_payload(app_store)

    _mount_optional_routers(app, app_store, use_fastapi=True)
    return app
