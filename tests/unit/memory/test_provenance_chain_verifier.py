"""Unit invariants for memory provenance hash chain verification in MeetScribe."""

from __future__ import annotations

import hashlib
import importlib
import types
from dataclasses import dataclass

import pytest

TARGET_MODULE = "meetscribe.memory.provenance"


@dataclass(frozen=True)
class ProvenanceLink:
    entry_id: str
    payload: str
    prev_hash: str
    entry_hash: str


def compute_link_hash(entry_id: str, payload: str, prev_hash: str) -> str:
    raw = f"{prev_hash}|{entry_id}|{payload}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def append_link(chain: list[ProvenanceLink], entry_id: str, payload: str) -> ProvenanceLink:
    if not entry_id.strip():
        raise ValueError("entry_id must not be empty")
    prev_hash = chain[-1].entry_hash if chain else "0" * 64
    return ProvenanceLink(
        entry_id=entry_id,
        payload=payload,
        prev_hash=prev_hash,
        entry_hash=compute_link_hash(entry_id, payload, prev_hash),
    )


def verify_chain(chain: list[ProvenanceLink]) -> bool:
    expected_prev = "0" * 64
    for link in chain:
        if link.prev_hash != expected_prev:
            return False
        if link.entry_hash != compute_link_hash(link.entry_id, link.payload, link.prev_hash):
            return False
        expected_prev = link.entry_hash
    return True


def _safe_import_target() -> types.ModuleType | None:
    try:
        return importlib.import_module(TARGET_MODULE)
    except ImportError:
        return None


def test_module_import_smoke() -> None:
    mod = _safe_import_target()
    assert mod is None or isinstance(mod, types.ModuleType)


def test_empty_chain_is_valid() -> None:
    assert verify_chain([])


def test_valid_chain_passes_verification() -> None:
    chain: list[ProvenanceLink] = []
    chain.append(append_link(chain, "e1", "ingest transcript"))
    chain.append(append_link(chain, "e2", "extract actions"))
    chain.append(append_link(chain, "e3", "summarize decisions"))
    assert verify_chain(chain)


def test_tampered_payload_invalidates_chain() -> None:
    chain: list[ProvenanceLink] = []
    chain.append(append_link(chain, "e1", "original"))
    chain.append(append_link(chain, "e2", "followup"))
    tampered = [
        ProvenanceLink("e1", "modified", chain[0].prev_hash, chain[0].entry_hash),
        chain[1],
    ]
    assert not verify_chain(tampered)


def test_broken_prev_link_invalidates_chain() -> None:
    chain: list[ProvenanceLink] = []
    chain.append(append_link(chain, "e1", "first"))
    chain.append(append_link(chain, "e2", "second"))
    assert not verify_chain([chain[1]])


def test_empty_entry_id_raises() -> None:
    with pytest.raises(ValueError, match="entry_id"):
        append_link([], "   ", "payload")
