"""MeetScribe HTTP API package with guarded optional dependencies."""

from __future__ import annotations

from meetscribe.api.app import (
    HAS_FASTAPI,
    MeetScribeFallbackApp,
    MeetScribeStore,
    create_app,
)
from meetscribe.api.middleware import (
    APIKeyValidator,
    RequestContext,
    SecurityHeaders,
    TokenBucketRateLimiter,
    build_cors_config,
)

__all__ = [
    "APIKeyValidator",
    "HAS_FASTAPI",
    "MeetScribeFallbackApp",
    "MeetScribeStore",
    "RequestContext",
    "SecurityHeaders",
    "TokenBucketRateLimiter",
    "build_cors_config",
    "create_app",
]
