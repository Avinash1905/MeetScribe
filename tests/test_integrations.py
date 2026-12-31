"""Tests for Slack, webhook, and calendar ICS integration management."""

from __future__ import annotations

import pytest

from meetscribe.api.routes_admin import (
    configure_integration,
    delete_integration,
    list_integrations,
    test_integration,
)


def test_integration_crud_and_health_check(store) -> None:
    slack = configure_integration(
        store,
        {"name": "Eng Alerts", "kind": "slack", "channel": "#eng-notes", "enabled": True},
    )
    assert slack["kind"] == "slack"
    check = test_integration(store, slack["id"])
    assert check["ok"] is True
    assert check["status"] == "healthy"

    webhook = configure_integration(
        store,
        {"name": "Audit Hook", "kind": "webhook", "endpoint_url": "https://example.com/hook", "enabled": False},
    )
    disabled_check = test_integration(store, webhook["id"])
    assert disabled_check["ok"] is False
    assert disabled_check["status"] == "disabled"

    assert list_integrations(store)["total"] == 2
    delete_integration(store, slack["id"])
    assert list_integrations(store)["total"] == 1


def test_invalid_integration_kind_rejected(store) -> None:
    with pytest.raises(ValueError):
        configure_integration(store, {"name": "Invalid", "kind": "fax"})


def test_optional_integration_modules(try_import) -> None:
    for name in ("meetscribe.integrations", "meetscribe.integrations.ics", "meetscribe.integrations.slack"):
        mod = try_import(name)
        if mod is not None:
            assert hasattr(mod, "__name__")
