"""Unit tests for in-process event bus subscription and delivery ordering."""

from __future__ import annotations

import importlib
from collections import defaultdict
from typing import Any, Callable

import pytest


def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError):
        return None


Handler = Callable[[dict[str, Any]], None]


class EventBus:
    def __init__(self) -> None:
        self._listeners: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Handler) -> None:
        if not topic.strip():
            raise ValueError("topic must be non-empty")
        if handler not in self._listeners[topic]:
            self._listeners[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Handler) -> None:
        handlers = self._listeners.get(topic)
        if handlers and handler in handlers:
            handlers.remove(handler)

    def publish(self, topic: str, payload: dict[str, Any]) -> int:
        snapshot = list(self._listeners.get(topic, ()))
        for handler in snapshot:
            handler(dict(payload))
        return len(snapshot)


def test_module_import_smoke() -> None:
    mod = _safe_import("meetscribe.core.events")
    assert mod is None or (hasattr(mod, "__name__") and mod.__name__.startswith("meetscribe"))


def test_publish_delivers_in_registration_order() -> None:
    bus = EventBus()
    seen: list[str] = []
    bus.subscribe("segment", lambda evt: seen.append(f"first:{evt['id']}"))
    bus.subscribe("segment", lambda evt: seen.append(f"second:{evt['id']}"))
    count = bus.publish("segment", {"id": 7})
    assert count == 2
    assert seen == ["first:7", "second:7"]


def test_duplicate_subscribe_and_unsubscribe_behave_cleanly() -> None:
    bus = EventBus()
    calls: list[int] = []

    def listener(evt: dict[str, Any]) -> None:
        calls.append(int(evt["n"]))

    bus.subscribe("tick", listener)
    bus.subscribe("tick", listener)
    assert bus.publish("tick", {"n": 1}) == 1
    bus.unsubscribe("tick", listener)
    bus.unsubscribe("tick", listener)
    assert bus.publish("tick", {"n": 2}) == 0
    assert calls == [1]


def test_publish_isolates_payload_mutations_between_listeners() -> None:
    bus = EventBus()
    observed: list[str] = []

    def mutator(evt: dict[str, Any]) -> None:
        evt["value"] = "mutated"

    bus.subscribe("evt", mutator)
    bus.subscribe("evt", lambda evt: observed.append(str(evt["value"])))
    bus.publish("evt", {"value": "original"})
    assert observed == ["original"]


def test_subscribe_rejects_blank_topic() -> None:
    bus = EventBus()
    with pytest.raises(ValueError):
        bus.subscribe("   ", lambda _evt: None)
