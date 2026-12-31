"""Smoke tests for MeetScribe package entrypoints and health payloads."""

from __future__ import annotations

import json

from meetscribe.api.app import health_payload, readiness_payload
from meetscribe.cli import main as cli_main


def test_health_and_readiness_payloads(store) -> None:
    health = health_payload("0.1.0")
    assert health["status"] == "ok"
    assert health["service"] == "meetscribe"
    assert health["version"] == "0.1.0"

    ready = readiness_payload(store)
    assert ready["status"] == "ready"
    assert ready["stats"]["meetings_count"] == 0


def test_cli_version_command(capsys) -> None:
    code = cli_main(["version", "--json"])
    assert code == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["service"] == "meetscribe"
    assert "version" in captured


def test_optional_main_module(try_import) -> None:
    mod = try_import("meetscribe.main")
    if mod is not None:
        assert hasattr(mod, "__file__")
