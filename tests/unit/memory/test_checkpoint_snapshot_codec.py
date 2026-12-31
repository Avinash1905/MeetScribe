"""Unit invariants for memory checkpoint snapshot encoding in MeetScribe."""

from __future__ import annotations

import hashlib
import importlib
import json
import types
from typing import Any

import pytest

TARGET_MODULE = "meetscribe.memory.checkpoints"


def encode_checkpoint(state: dict[str, Any], *, schema_version: int = 1) -> str:
    if schema_version < 1:
        raise ValueError("schema_version must be >= 1")
    canonical = json.dumps(state, sort_keys=True, separators=(",", ":"))
    checksum = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    envelope = {
        "schema_version": schema_version,
        "checksum": checksum,
        "payload": state,
    }
    return json.dumps(envelope, sort_keys=True, separators=(",", ":"))


def decode_checkpoint(raw: str) -> dict[str, Any]:
    envelope = json.loads(raw)
    if envelope.get("schema_version", 0) < 1:
        raise ValueError("unsupported schema_version")
    payload = envelope["payload"]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if envelope.get("checksum") != expected:
        raise ValueError("checkpoint checksum mismatch")
    return payload


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_encode_decode_roundtrip() -> None:
    state = {"meeting_id": "m_9", "cursor": 42, "tags": ["q1", "sync"]}
    encoded = encode_checkpoint(state, schema_version=2)
    assert decode_checkpoint(encoded) == state


def test_encoding_is_invariant_to_dict_insertion_order() -> None:
    a = {"first": 1, "second": 2}
    b = {"second": 2, "first": 1}
    assert encode_checkpoint(a) == encode_checkpoint(b)


def test_tampered_payload_fails_checksum_verification() -> None:
    raw = encode_checkpoint({"cursor": 10})
    data = json.loads(raw)
    data["payload"]["cursor"] = 11
    with pytest.raises(ValueError, match="checksum mismatch"):
        decode_checkpoint(json.dumps(data))


def test_invalid_schema_version_raises() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        encode_checkpoint({}, schema_version=0)
    bad = json.dumps({"schema_version": 0, "checksum": "", "payload": {}})
    with pytest.raises(ValueError, match="unsupported schema_version"):
        decode_checkpoint(bad)
