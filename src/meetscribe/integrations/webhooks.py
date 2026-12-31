"""HMAC-SHA256 webhook signer, verifier, and retry-aware dispatcher."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from meetscribe.integrations.base import DeliveryResult, RetryPolicy

SIGNATURE_HEADER = "X-MeetScribe-Signature"
EVENT_HEADER = "X-MeetScribe-Event"
DELIVERY_ID_HEADER = "X-MeetScribe-Delivery"

TransportFn = Callable[[str, bytes, Mapping[str, str], float], tuple[int, str]]


def compute_signature(secret: str, timestamp: int, payload_bytes: bytes) -> str:
    """Compute hex-encoded HMAC-SHA256 digest over `<timestamp>.<payload>`."""
    signed_content = f"{timestamp}.".encode("utf-8") + payload_bytes
    return hmac.new(
        secret.encode("utf-8"),
        signed_content,
        hashlib.sha256,
    ).hexdigest()


def build_signature_header(
    secret: str, payload_bytes: bytes, timestamp: int | None = None
) -> str:
    """Format a Stripe-style `t=<ts>,v1=<hex>` webhook signature header."""
    ts = int(time.time()) if timestamp is None else int(timestamp)
    digest = compute_signature(secret, ts, payload_bytes)
    return f"t={ts},v1={digest}"


def parse_signature_header(header: str) -> tuple[int, str]:
    """Parse `t=<ts>,v1=<hex>` signature header into `(timestamp, signature)`."""
    parts: dict[str, str] = {}
    for segment in header.split(","):
        if "=" not in segment:
            continue
        key, val = segment.strip().split("=", 1)
        parts[key] = val
    if "t" not in parts or "v1" not in parts:
        raise ValueError("Malformed signature header; expected 't=<ts>,v1=<sig>'")
    return int(parts["t"]), parts["v1"]


def verify_signature(
    secret: str,
    payload_bytes: bytes,
    header: str,
    tolerance_seconds: int = 300,
    now_ts: int | None = None,
) -> bool:
    """Verify HMAC-SHA256 signature and replay window in constant time."""
    try:
        ts, provided = parse_signature_header(header)
    except ValueError:
        return False
    current = int(time.time()) if now_ts is None else int(now_ts)
    if tolerance_seconds >= 0 and abs(current - ts) > tolerance_seconds:
        return False
    expected = compute_signature(secret, ts, payload_bytes)
    return hmac.compare_digest(expected, provided)


@dataclass(frozen=True, slots=True)
class WebhookSubscription:
    """Registered webhook endpoint and event filter configuration."""

    subscription_id: str
    url: str
    secret: str
    events: frozenset[str] = field(default_factory=lambda: frozenset({"*"}))
    enabled: bool = True
    timeout_seconds: float = 10.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    headers: Mapping[str, str] = field(default_factory=dict)

    def accepts(self, event_type: str) -> bool:
        """Return True if this subscription is enabled and matches `event_type`."""
        return self.enabled and ("*" in self.events or event_type in self.events)


@dataclass(frozen=True, slots=True)
class WebhookAttempt:
    """Individual HTTP delivery attempt record."""

    delivery_id: str
    subscription_id: str
    attempt: int
    status_code: int
    success: bool
    response_body: str = ""
    delay_before_next_seconds: float = 0.0


def _noop_transport(
    url: str, body: bytes, headers: Mapping[str, str], timeout: float
) -> tuple[int, str]:
    del url, body, headers, timeout
    return 202, "accepted (dry-run)"


class WebhookDispatcher:
    """Signs and dispatches JSON event payloads to matching webhook subscriptions."""

    def __init__(
        self,
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._transport = transport or _noop_transport
        self._sleep = sleep_fn or (lambda _seconds: None)
        self._subscriptions: dict[str, WebhookSubscription] = {}
        self._attempts: list[WebhookAttempt] = []

    def register(self, subscription: WebhookSubscription) -> None:
        """Register or replace a webhook subscription."""
        if not subscription.url.startswith(("http://", "https://")):
            raise ValueError(f"Webhook URL must use http/https: {subscription.url!r}")
        if not subscription.secret:
            raise ValueError("Webhook secret cannot be empty")
        self._subscriptions[subscription.subscription_id] = subscription

    def unregister(self, subscription_id: str) -> bool:
        """Remove a webhook subscription by ID."""
        return self._subscriptions.pop(subscription_id, None) is not None

    def dispatch(
        self,
        event_type: str,
        payload: Mapping[str, Any],
        timestamp: int | None = None,
    ) -> list[DeliveryResult]:
        """Deliver `payload` to all enabled subscriptions matching `event_type`."""
        envelope = {
            "event": event_type,
            "timestamp": int(time.time()) if timestamp is None else int(timestamp),
            "data": dict(payload),
        }
        body = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        results: list[DeliveryResult] = []

        for sub in self._subscriptions.values():
            if not sub.accepts(event_type):
                continue
            results.append(self._deliver_one(sub, event_type, body, envelope["timestamp"]))
        return results

    def _deliver_one(
        self,
        sub: WebhookSubscription,
        event_type: str,
        body: bytes,
        timestamp: int,
    ) -> DeliveryResult:
        delivery_id = f"whd_{uuid.uuid4().hex[:12]}"
        signature = build_signature_header(sub.secret, body, timestamp=timestamp)
        headers = {
            "Content-Type": "application/json",
            EVENT_HEADER: event_type,
            DELIVERY_ID_HEADER: delivery_id,
            SIGNATURE_HEADER: signature,
            **dict(sub.headers),
        }

        last_status = 0
        last_message = ""
        for attempt in range(1, sub.retry_policy.max_attempts + 1):
            try:
                status_code, resp_text = self._transport(
                    sub.url, body, headers, sub.timeout_seconds
                )
            except Exception as exc:  # pragma: no cover - captured as retryable failure
                status_code, resp_text = 0, str(exc)

            ok = 200 <= status_code < 300
            retryable = status_code == 0 or status_code == 429 or status_code >= 500
            delay = (
                sub.retry_policy.delay_for_attempt(attempt)
                if (not ok and retryable and attempt < sub.retry_policy.max_attempts)
                else 0.0
            )
            self._attempts.append(
                WebhookAttempt(
                    delivery_id=delivery_id,
                    subscription_id=sub.subscription_id,
                    attempt=attempt,
                    status_code=status_code,
                    success=ok,
                    response_body=resp_text[:200],
                    delay_before_next_seconds=delay,
                )
            )
            last_status = status_code
            last_message = resp_text
            if ok or not retryable:
                return DeliveryResult(
                    adapter="webhook",
                    target=sub.url,
                    success=ok,
                    status_code=status_code,
                    external_id=delivery_id,
                    message=resp_text,
                    payload_size=len(body),
                    metadata={"attempts": attempt, "subscription_id": sub.subscription_id},
                )
            if delay > 0:
                self._sleep(delay)

        return DeliveryResult(
            adapter="webhook",
            target=sub.url,
            success=False,
            status_code=last_status,
            external_id=delivery_id,
            message=last_message or "exhausted retry attempts",
            payload_size=len(body),
            metadata={
                "attempts": sub.retry_policy.max_attempts,
                "subscription_id": sub.subscription_id,
            },
        )

    def attempt_history(self) -> Sequence[WebhookAttempt]:
        """Return immutable snapshot of recorded webhook delivery attempts."""
        return tuple(self._attempts)
