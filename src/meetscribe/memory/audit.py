"""Tamper-evident SHA-256 hash-chained audit log for MeetScribe."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

GENESIS_HASH = "0" * 64


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _compute_entry_hash(
    seq: int,
    timestamp: str,
    actor: str,
    action: str,
    resource_type: str,
    resource_id: str,
    outcome: str,
    metadata: Mapping[str, Any],
    prev_hash: str,
) -> str:
    body = {
        "seq": seq,
        "timestamp": timestamp,
        "actor": actor,
        "action": action,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "outcome": outcome,
        "metadata": dict(metadata),
        "prev_hash": prev_hash,
    }
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """Immutable hash-chained audit log entry."""

    seq: int
    timestamp: str
    actor: str
    action: str
    resource_type: str
    resource_id: str
    outcome: str
    prev_hash: str
    entry_hash: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit event to a plain dictionary."""
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "action": self.action,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "outcome": self.outcome,
            "metadata": dict(self.metadata),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditEvent:
        """Deserialize an audit event from a dictionary."""
        return cls(
            seq=int(data["seq"]),
            timestamp=str(data["timestamp"]),
            actor=str(data["actor"]),
            action=str(data["action"]),
            resource_type=str(data["resource_type"]),
            resource_id=str(data["resource_id"]),
            outcome=str(data["outcome"]),
            prev_hash=str(data["prev_hash"]),
            entry_hash=str(data["entry_hash"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Result returned by `AuditLog.verify_chain`."""

    valid: bool
    checked_count: int
    broken_seq: int | None = None
    reason: str = ""


class AuditLog:
    """Append-only audit log protected by a SHA-256 hash chain."""

    def __init__(self, initial_events: Sequence[AuditEvent] = ()) -> None:
        self._events: list[AuditEvent] = list(initial_events)

    def __len__(self) -> int:
        return len(self._events)

    @property
    def tip_hash(self) -> str:
        """Latest hash in the chain, or `GENESIS_HASH` if empty."""
        return self._events[-1].entry_hash if self._events else GENESIS_HASH

    def append(
        self,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str,
        outcome: str = "success",
        metadata: Mapping[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> AuditEvent:
        """Append a newly hashed audit event to the chain."""
        seq = len(self._events)
        ts_obj = timestamp or datetime.now(timezone.utc)
        if ts_obj.tzinfo is None:
            ts_obj = ts_obj.replace(tzinfo=timezone.utc)
        ts_str = ts_obj.isoformat()
        meta = dict(metadata or {})
        prev_hash = self.tip_hash
        entry_hash = _compute_entry_hash(
            seq=seq,
            timestamp=ts_str,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            metadata=meta,
            prev_hash=prev_hash,
        )
        event = AuditEvent(
            seq=seq,
            timestamp=ts_str,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            metadata=meta,
        )
        self._events.append(event)
        return event

    def events(self) -> list[AuditEvent]:
        """Return a shallow copy of all logged events."""
        return list(self._events)

    def query(
        self,
        actor: str | None = None,
        action: str | None = None,
        resource_type: str | None = None,
        resource_id: str | None = None,
        outcome: str | None = None,
    ) -> list[AuditEvent]:
        """Filter audit events matching all provided criteria."""
        results: list[AuditEvent] = []
        for ev in self._events:
            if actor is not None and ev.actor != actor:
                continue
            if action is not None and ev.action != action:
                continue
            if resource_type is not None and ev.resource_type != resource_type:
                continue
            if resource_id is not None and ev.resource_id != resource_id:
                continue
            if outcome is not None and ev.outcome != outcome:
                continue
            results.append(ev)
        return results

    def verify_chain(self) -> VerificationResult:
        """Recompute every entry hash and verify linkage from genesis."""
        expected_prev = GENESIS_HASH
        for expected_seq, ev in enumerate(self._events):
            if ev.seq != expected_seq:
                return VerificationResult(
                    valid=False,
                    checked_count=expected_seq,
                    broken_seq=ev.seq,
                    reason=f"Sequence gap: expected {expected_seq}, found {ev.seq}",
                )
            if ev.prev_hash != expected_prev:
                return VerificationResult(
                    valid=False,
                    checked_count=expected_seq,
                    broken_seq=ev.seq,
                    reason="prev_hash mismatch (chain broken)",
                )
            recomputed = _compute_entry_hash(
                seq=ev.seq,
                timestamp=ev.timestamp,
                actor=ev.actor,
                action=ev.action,
                resource_type=ev.resource_type,
                resource_id=ev.resource_id,
                outcome=ev.outcome,
                metadata=ev.metadata,
                prev_hash=ev.prev_hash,
            )
            if ev.entry_hash != recomputed:
                return VerificationResult(
                    valid=False,
                    checked_count=expected_seq,
                    broken_seq=ev.seq,
                    reason="entry_hash mismatch (payload tampered)",
                )
            expected_prev = ev.entry_hash
        return VerificationResult(valid=True, checked_count=len(self._events))

    def save_jsonl(self, path: str | Path) -> None:
        """Write all audit events to a newline-delimited JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [_canonical_json(ev.to_dict()) for ev in self._events]
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    @classmethod
    def load_jsonl(cls, path: str | Path) -> AuditLog:
        """Load audit events from a JSONL file without mutating entries."""
        raw = Path(path).read_text(encoding="utf-8")
        events = [
            AuditEvent.from_dict(json.loads(line))
            for line in raw.splitlines()
            if line.strip()
        ]
        return cls(initial_events=events)
