"""Generic plugin registry and lightweight dependency injection container."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from meetscribe.core.exceptions import (
    DependencyResolutionError,
    PluginNotFoundError,
    RegistryError,
)

T = TypeVar("T")
Lifetime = Literal["singleton", "transient"]


@dataclass(frozen=True, slots=True)
class PluginEntry(Generic[T]):
    """Metadata and target object/factory stored inside a :class:`PluginRegistry`."""

    name: str
    item: T
    description: str = ""
    version: str = "1.0.0"
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class PluginRegistry(Generic[T]):
    """Thread-safe named registry supporting decorator registration and lookup."""

    def __init__(self, namespace: str) -> None:
        if not namespace.strip():
            raise ValueError("namespace must be non-empty")
        self.namespace = namespace
        self._lock = threading.RLock()
        self._entries: dict[str, PluginEntry[T]] = {}

    def register(
        self,
        name: str,
        item: T,
        *,
        description: str = "",
        version: str = "1.0.0",
        tags: tuple[str, ...] = (),
        metadata: dict[str, Any] | None = None,
        override: bool = False,
    ) -> T:
        """Register ``item`` under ``name``."""
        key = name.strip().lower()
        if not key:
            raise RegistryError(f"Plugin name in '{self.namespace}' cannot be empty")
        with self._lock:
            if key in self._entries and not override:
                raise RegistryError(
                    f"Plugin '{key}' is already registered in '{self.namespace}'"
                )
            self._entries[key] = PluginEntry(
                name=key,
                item=item,
                description=description,
                version=version,
                tags=tags,
                metadata=dict(metadata or {}),
            )
        return item

    def decorator(
        self,
        name: str,
        *,
        description: str = "",
        version: str = "1.0.0",
        tags: tuple[str, ...] = (),
        override: bool = False,
    ) -> Callable[[T], T]:
        """Decorator shorthand for registering classes or factory functions."""

        def _wrap(target: T) -> T:
            return self.register(
                name,
                target,
                description=description,
                version=version,
                tags=tags,
                override=override,
            )

        return _wrap

    def get(self, name: str) -> T:
        """Return the registered plugin for ``name`` or raise :class:`PluginNotFoundError`."""
        key = name.strip().lower()
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            available = ", ".join(self.names())
            raise PluginNotFoundError(
                f"Unknown plugin '{key}' in '{self.namespace}' (available: {available or 'none'})",
                context={"namespace": self.namespace, "plugin": key},
            )
        return entry.item

    def get_entry(self, name: str) -> PluginEntry[T]:
        """Return the full :class:`PluginEntry` including metadata."""
        key = name.strip().lower()
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            raise PluginNotFoundError(
                f"Unknown plugin '{key}' in '{self.namespace}'",
                context={"namespace": self.namespace, "plugin": key},
            )
        return entry

    def unregister(self, name: str) -> bool:
        """Remove a registered plugin, returning True if it existed."""
        key = name.strip().lower()
        with self._lock:
            return self._entries.pop(key, None) is not None

    def names(self) -> list[str]:
        """Return sorted list of registered plugin keys."""
        with self._lock:
            return sorted(self._entries.keys())

    def by_tag(self, tag: str) -> list[PluginEntry[T]]:
        """Return all plugin entries annotated with ``tag``."""
        with self._lock:
            return [entry for entry in self._entries.values() if tag in entry.tags]

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        with self._lock:
            return name.strip().lower() in self._entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


@dataclass(slots=True)
class _Binding:
    factory: Callable[[Container], Any]
    lifetime: Lifetime


class Container:
    """Minimal dependency injection container with cycle detection."""

    def __init__(self, parent: Container | None = None) -> None:
        self._parent = parent
        self._lock = threading.RLock()
        self._bindings: dict[Any, _Binding] = {}
        self._singletons: dict[Any, Any] = {}
        self._resolving: threading.local = threading.local()

    def register_instance(self, key: Any, instance: Any, *, override: bool = False) -> None:
        """Bind a pre-constructed singleton instance to ``key``."""
        with self._lock:
            if key in self._bindings and not override:
                raise RegistryError(f"Dependency {key!r} is already registered")
            self._bindings[key] = _Binding(factory=lambda _: instance, lifetime="singleton")
            self._singletons[key] = instance

    def register_factory(
        self,
        key: Any,
        factory: Callable[[Container], Any],
        *,
        lifetime: Lifetime = "singleton",
        override: bool = False,
    ) -> None:
        """Bind a factory callable producing dependencies for ``key``."""
        with self._lock:
            if key in self._bindings and not override:
                raise RegistryError(f"Dependency {key!r} is already registered")
            self._bindings[key] = _Binding(factory=factory, lifetime=lifetime)
            self._singletons.pop(key, None)

    def resolve(self, key: Any) -> Any:
        """Resolve ``key`` honoring lifetime scope and detecting circular dependencies."""
        stack: list[Any] = getattr(self._resolving, "stack", [])
        if key in stack:
            cycle = " -> ".join(repr(item) for item in [*stack, key])
            raise DependencyResolutionError(f"Circular dependency detected: {cycle}")

        with self._lock:
            if key in self._singletons:
                return self._singletons[key]
            binding = self._bindings.get(key)

        if binding is None:
            if self._parent is not None:
                return self._parent.resolve(key)
            raise DependencyResolutionError(f"No dependency registered for {key!r}")

        new_stack = [*stack, key]
        self._resolving.stack = new_stack
        try:
            instance = binding.factory(self)
        finally:
            self._resolving.stack = stack

        if binding.lifetime == "singleton":
            with self._lock:
                self._singletons[key] = instance
        return instance

    def child_scope(self) -> Container:
        """Create a scoped child container that falls back to this container."""
        return Container(parent=self)

    def registered_keys(self) -> list[Any]:
        """Return all keys bound directly in this container."""
        with self._lock:
            return list(self._bindings.keys())
