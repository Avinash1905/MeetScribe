"""Whisper/cloud ASR adapter, local fallback adapter, and resilient fallback router."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from meetscribe.core.exceptions import (
    CircuitOpenError,
    ProviderFallbackExhaustedError,
    ProviderUnavailableError,
    TranscriptionError,
)
from meetscribe.core.resilience import CircuitBreaker, RetryPolicy, execute_with_retry
from meetscribe.transcription.base import (
    ASRProvider,
    ASRRequest,
    ASRResult,
    BaseASRProvider,
)


@dataclass(frozen=True, slots=True)
class CloudASRConfig:
    """Endpoint and authentication configuration for a Whisper-compatible cloud API."""

    endpoint_url: str
    api_key: str
    provider_name: str = "whisper_cloud"
    default_model: str = "whisper-1"
    timeout_seconds: float = 60.0
    extra_headers: tuple[tuple[str, str], ...] = ()


TransportFn = Callable[[str, bytes, dict[str, str], float], dict[str, Any]]


def _default_json_post(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout_seconds: float,
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code in {408, 429} or exc.code >= 500:
            raise ProviderUnavailableError(
                f"ASR HTTP {exc.code} from {url}",
                context={"status_code": exc.code, "url": url},
                cause=exc,
            ) from exc
        raise TranscriptionError(
            f"ASR HTTP {exc.code} client error from {url}",
            context={"status_code": exc.code, "url": url},
            cause=exc,
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderUnavailableError(
            f"Network failure calling ASR endpoint {url}: {exc}",
            context={"url": url},
            cause=exc,
        ) from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TranscriptionError(
            f"Invalid JSON response from ASR endpoint {url}",
            cause=exc,
        ) from exc
    if not isinstance(parsed, dict):
        raise TranscriptionError("Expected JSON object from ASR endpoint")
    return parsed


class WhisperCloudAdapter(BaseASRProvider):
    """Adapter calling a Whisper-style cloud transcription endpoint over HTTP."""

    def __init__(
        self,
        config: CloudASRConfig,
        *,
        transport: TransportFn | None = None,
    ) -> None:
        self.config = config
        self.name = config.provider_name
        self._transport = transport or _default_json_post

    def is_available(self) -> bool:
        """Return True when endpoint URL and API key are configured."""
        return bool(self.config.endpoint_url.strip() and self.config.api_key.strip())

    def _transcribe_impl(self, request: ASRRequest) -> ASRResult:
        if not self.is_available():
            raise ProviderUnavailableError(
                f"Provider '{self.name}' is missing endpoint_url or api_key"
            )
        start_ns = time.perf_counter_ns()
        audio_bytes = request.audio_bytes
        if audio_bytes is None and request.audio_path is not None:
            audio_bytes = request.audio_path.read_bytes()

        payload = {
            "model": request.model or self.config.default_model,
            "language": request.language,
            "prompt": request.prompt,
            "diarize": request.diarize,
            "sample_rate_hz": request.sample_rate_hz,
            "audio_size_bytes": len(audio_bytes or b""),
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        for key, value in self.config.extra_headers:
            headers[key] = value

        response = self._transport(
            self.config.endpoint_url,
            json.dumps(payload).encode("utf-8"),
            headers,
            self.config.timeout_seconds,
        )
        raw_segments = response.get("segments")
        if not isinstance(raw_segments, list):
            text = str(response.get("text") or "").strip()
            raw_segments = (
                [{"start": 0.0, "end": float(response.get("duration") or 0.0), "text": text}]
                if text
                else []
            )
        language = str(response.get("language") or request.language or "en")
        segments = self.build_segments(raw_segments, prefix=self.name, default_language=language)
        latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return ASRResult(
            provider=self.name,
            model=str(response.get("model") or payload["model"]),
            language=language,
            segments=segments,
            latency_ms=latency_ms,
            raw_metadata={"endpoint": self.config.endpoint_url},
        )


class LocalFallbackASR(BaseASRProvider):
    """Deterministic offline fallback provider returning canned or caller-supplied text."""

    def __init__(
        self,
        *,
        name: str = "local_fallback",
        transcript_lookup: dict[str, str] | None = None,
        default_text: str = "",
    ) -> None:
        self.name = name
        self._lookup = dict(transcript_lookup or {})
        self._default_text = default_text

    def _transcribe_impl(self, request: ASRRequest) -> ASRResult:
        start_ns = time.perf_counter_ns()
        key = str(request.audio_path) if request.audio_path is not None else "__bytes__"
        text = self._lookup.get(key, self._default_text).strip()
        duration = float(request.metadata.get("duration_seconds", 0.0))
        segments = (
            self.build_segments(
                [{"start": 0.0, "end": max(0.0, duration), "text": text, "confidence": 0.5}],
                prefix="fallback",
                default_language=request.language or "en",
            )
            if text
            else ()
        )
        latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return ASRResult(
            provider=self.name,
            model="local-offline",
            language=request.language or "en",
            segments=segments,
            latency_ms=latency_ms,
            raw_metadata={"fallback": True},
        )


class FallbackASRRouter:
    """Try ordered ASR providers with per-provider retry and circuit breaker guards."""

    def __init__(
        self,
        providers: Sequence[ASRProvider],
        *,
        retry_policy: RetryPolicy | None = None,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
    ) -> None:
        if not providers:
            raise ValueError("FallbackASRRouter requires at least one ASRProvider")
        self.providers = list(providers)
        self.retry_policy = retry_policy or RetryPolicy(max_attempts=2, base_delay_seconds=0.05)
        self._breakers: dict[str, CircuitBreaker] = {
            provider.name: CircuitBreaker(
                f"asr:{provider.name}",
                failure_threshold=failure_threshold,
                recovery_timeout_seconds=recovery_timeout_seconds,
            )
            for provider in self.providers
        }

    def transcribe(self, request: ASRRequest) -> ASRResult:
        """Attempt each available provider in order until one succeeds."""
        attempts: list[dict[str, Any]] = []
        for provider in self.providers:
            if not provider.is_available():
                attempts.append({"provider": provider.name, "reason": "unavailable"})
                continue
            breaker = self._breakers[provider.name]
            try:
                return execute_with_retry(
                    lambda p=provider, b=breaker: b.call(p.transcribe, request),  # type: ignore[misc]
                    policy=self.retry_policy,
                )
            except (CircuitOpenError, ProviderUnavailableError, TranscriptionError) as exc:
                attempts.append(
                    {
                        "provider": provider.name,
                        "error": type(exc).__name__,
                        "message": str(exc),
                    }
                )
            except Exception as exc:
                attempts.append(
                    {
                        "provider": provider.name,
                        "error": type(exc).__name__,
                        "message": str(exc),
                    }
                )
        raise ProviderFallbackExhaustedError(
            f"All {len(self.providers)} ASR provider(s) failed to transcribe audio",
            attempts=attempts,
        )

    def breaker_states(self) -> dict[str, str]:
        """Return current circuit breaker states keyed by provider name."""
        return {name: breaker.state.value for name, breaker in self._breakers.items()}
