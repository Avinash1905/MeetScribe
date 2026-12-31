"""Shared protocols, context models, and registry for MeetScribe integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class ActionItem:
    """Structured action item exported by meeting integrations."""

    item_id: str
    title: str
    assignee: str = "Unassigned"
    due_date: str | None = None
    priority: str = "medium"
    status: str = "open"
    description: str = ""
    source_quote: str = ""
    labels: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MeetingDecision:
    """Structured decision captured during a meeting."""

    decision_id: str
    summary: str
    owner: str = ""
    rationale: str = ""
    source_quote: str = ""


@dataclass(frozen=True, slots=True)
class IntegrationContext:
    """Canonical post-meeting payload passed to every integration adapter."""

    workspace_id: str
    meeting_id: str
    title: str
    started_at: datetime
    duration_seconds: int
    participants: tuple[str, ...]
    summary: str
    action_items: tuple[ActionItem, ...] = ()
    decisions: tuple[MeetingDecision, ...] = ()
    key_topics: tuple[str, ...] = ()
    transcript_url: str = ""
    recording_url: str = ""
    organizer: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration_minutes(self) -> int:
        """Meeting duration rounded to the nearest minute."""
        return max(0, int(round(self.duration_seconds / 60)))


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff retry settings for integration delivery."""

    max_attempts: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    backoff_factor: float = 2.0

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds cannot be negative")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds cannot be less than base_delay_seconds")
        if self.backoff_factor < 1.0:
            raise ValueError("backoff_factor must be at least 1.0")

    def delay_for_attempt(self, attempt: int) -> float:
        """Compute delay before retrying after failed 1-based `attempt`."""
        if attempt <= 0:
            return 0.0
        delay = self.base_delay_seconds * (self.backoff_factor ** (attempt - 1))
        return min(delay, self.max_delay_seconds)


@dataclass(frozen=True, slots=True)
class AdapterConfig:
    """Runtime configuration supplied to an integration adapter."""

    name: str
    enabled: bool = True
    endpoint: str = ""
    timeout_seconds: float = 10.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DeliveryResult:
    """Outcome record returned when an adapter delivers a payload."""

    adapter: str
    target: str
    success: bool
    status_code: int = 200
    external_id: str = ""
    message: str = ""
    payload_size: int = 0
    delivered_at: datetime = field(default_factory=utc_now)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class IntegrationAdapter(Protocol):
    """Protocol implemented by all outbound MeetScribe integrations."""

    @property
    def name(self) -> str:
        """Unique adapter identifier."""
        ...

    def validate_config(self, config: AdapterConfig) -> list[str]:
        """Return a list of configuration validation errors (empty if valid)."""
        ...

    def format_payload(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> dict[str, Any]:
        """Transform `context` into a provider-specific payload dictionary."""
        ...

    def deliver(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> DeliveryResult:
        """Format and deliver `context` according to `config`."""
        ...


class BaseIntegrationAdapter(ABC):
    """Convenience base class with payload sizing and result construction helpers."""

    adapter_name: str = "base"

    @property
    def name(self) -> str:
        """Unique adapter identifier."""
        return self.adapter_name

    def validate_config(self, config: AdapterConfig) -> list[str]:
        """Validate common configuration fields."""
        errors: list[str] = []
        if not config.name:
            errors.append("config.name is required")
        if config.timeout_seconds <= 0:
            errors.append("config.timeout_seconds must be positive")
        return errors

    @abstractmethod
    def format_payload(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> dict[str, Any]:
        """Build the provider-specific outbound payload."""

    def deliver(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> DeliveryResult:
        """Validate, format, and return a dry-run delivery receipt."""
        errors = self.validate_config(config)
        if errors:
            return DeliveryResult(
                adapter=self.name,
                target=config.endpoint,
                success=False,
                status_code=400,
                message="; ".join(errors),
            )
        payload = self.format_payload(context, config)
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return DeliveryResult(
            adapter=self.name,
            target=config.endpoint or self.name,
            success=True,
            status_code=200,
            external_id=f"{self.name}:{context.meeting_id}",
            message="payload formatted and ready for transport",
            payload_size=len(encoded),
        )


class AdapterRegistry:
    """Registers integration adapters and dispatches post-meeting contexts."""

    def __init__(self) -> None:
        self._adapters: dict[str, IntegrationAdapter] = {}

    def register(self, adapter: IntegrationAdapter) -> None:
        """Register an adapter instance by its `name`."""
        if not adapter.name:
            raise ValueError("Adapter name cannot be empty")
        self._adapters[adapter.name] = adapter

    def get(self, name: str) -> IntegrationAdapter:
        """Look up a registered adapter by name."""
        adapter = self._adapters.get(name)
        if adapter is None:
            raise KeyError(f"Unknown integration adapter: {name}")
        return adapter

    def names(self) -> list[str]:
        """Return sorted list of registered adapter names."""
        return sorted(self._adapters.keys())

    def dispatch_all(
        self,
        context: IntegrationContext,
        configs: Sequence[AdapterConfig],
    ) -> list[DeliveryResult]:
        """Deliver `context` to every enabled configured adapter."""
        results: list[DeliveryResult] = []
        for cfg in configs:
            if not cfg.enabled:
                continue
            adapter = self._adapters.get(cfg.name)
            if adapter is None:
                results.append(
                    DeliveryResult(
                        adapter=cfg.name,
                        target=cfg.endpoint,
                        success=False,
                        status_code=404,
                        message=f"Adapter {cfg.name!r} is not registered",
                    )
                )
                continue
            results.append(adapter.deliver(context, cfg))
        return results
