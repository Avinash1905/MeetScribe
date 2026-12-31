"""Integration configuration, audit log, retention, and metrics routes."""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Optional

from meetscribe.api.app import MeetScribeStore, utc_now_iso
from meetscribe.api.schemas import (
    IntegrationConfig,
    IntegrationResponse,
    model_to_dict,
    validate_integration_kind,
)

try:
    from fastapi import APIRouter, HTTPException, Query

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    APIRouter = Any  # type: ignore[misc,assignment]
    HTTPException = None  # type: ignore[assignment]
    Query = None  # type: ignore[assignment]
    HAS_FASTAPI = False


def list_integrations(store: MeetScribeStore) -> Dict[str, Any]:
    with store._lock:
        items = list(store.integrations.values())
    return {"items": items, "total": len(items)}


def configure_integration(
    store: MeetScribeStore,
    payload: Dict[str, Any] | IntegrationConfig,
    actor: str = "admin",
) -> Dict[str, Any]:
    req = payload if isinstance(payload, IntegrationConfig) else IntegrationConfig(**payload)
    kind = validate_integration_kind(req.kind)
    integration_id = f"int_{uuid.uuid4().hex[:10]}"
    record = model_to_dict(
        IntegrationResponse(
            id=integration_id,
            name=req.name.strip(),
            kind=kind,
            enabled=req.enabled,
            endpoint_url=req.endpoint_url,
            channel=req.channel,
            events=list(req.events),
            created_at=utc_now_iso(),
            last_status="configured",
        )
    )
    with store._lock:
        store.integrations[integration_id] = record
    store.record_audit(
        "integration.configured",
        actor=actor,
        resource_type="integration",
        resource_id=integration_id,
        metadata={"kind": kind, "name": req.name},
    )
    return record


def test_integration(store: MeetScribeStore, integration_id: str, actor: str = "admin") -> Dict[str, Any]:
    with store._lock:
        item = store.integrations.get(integration_id)
        if item is None:
            raise KeyError(f"Integration not found: {integration_id}")
        item["last_status"] = "healthy" if item.get("enabled") else "disabled"
        status = item["last_status"]
    store.record_audit(
        "integration.tested",
        actor=actor,
        resource_type="integration",
        resource_id=integration_id,
        metadata={"status": status},
    )
    return {"id": integration_id, "ok": status == "healthy", "status": status, "checked_at": utc_now_iso()}


def delete_integration(store: MeetScribeStore, integration_id: str, actor: str = "admin") -> Dict[str, Any]:
    with store._lock:
        if integration_id not in store.integrations:
            raise KeyError(f"Integration not found: {integration_id}")
        store.integrations.pop(integration_id)
    store.record_audit("integration.deleted", actor=actor, resource_type="integration", resource_id=integration_id)
    return {"deleted": True, "id": integration_id}


def list_audit_events(
    store: MeetScribeStore,
    action: Optional[str] = None,
    resource_id: Optional[str] = None,
    limit: int = 100,
) -> Dict[str, Any]:
    with store._lock:
        events = list(store.audit_events)
    if action:
        events = [e for e in events if e["action"] == action]
    if resource_id:
        events = [e for e in events if e.get("resource_id") == resource_id]
    events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    return {"events": events[: max(1, limit)], "total": len(events)}


def export_audit_log(store: MeetScribeStore, fmt: str = "jsonl") -> Dict[str, Any]:
    with store._lock:
        events = list(store.audit_events)
    if fmt == "json":
        content = json.dumps(events, indent=2)
    else:
        content = "\n".join(json.dumps(e) for e in events)
    return {"format": fmt, "count": len(events), "content": content}


def get_retention_policy(store: MeetScribeStore) -> Dict[str, Any]:
    with store._lock:
        return dict(store.retention_policy)


def update_retention_policy(store: MeetScribeStore, updates: Dict[str, Any], actor: str = "admin") -> Dict[str, Any]:
    allowed_int_keys = ("audio_days", "transcript_days", "audit_log_days")
    with store._lock:
        for key in allowed_int_keys:
            if key in updates:
                value = int(updates[key])
                if value < 1:
                    raise ValueError(f"{key} must be >= 1")
                store.retention_policy[key] = value
        if "pii_redaction_enabled" in updates:
            store.retention_policy["pii_redaction_enabled"] = bool(updates["pii_redaction_enabled"])
        policy = dict(store.retention_policy)
    store.record_audit("retention.updated", actor=actor, resource_type="policy", metadata=policy)
    return policy


def get_metrics(store: MeetScribeStore) -> Dict[str, Any]:
    return {"service": "meetscribe", "timestamp": utc_now_iso(), **store.stats()}


def build_admin_router(store: MeetScribeStore) -> Any:
    """Return a FastAPI APIRouter for admin endpoints or fallback route specs."""
    if not HAS_FASTAPI:
        return [
            {"method": "GET", "path": "/api/v1/admin/integrations", "handler": lambda: list_integrations(store)},
            {"method": "GET", "path": "/api/v1/admin/audit", "handler": lambda action=None, resource_id=None, limit=100: list_audit_events(store, action, resource_id, limit)},
            {"method": "GET", "path": "/api/v1/admin/metrics", "handler": lambda: get_metrics(store)},
        ]

    router = APIRouter(prefix="/api/v1/admin", tags=["admin"])

    @router.get("/integrations")
    def _list_int() -> Dict[str, Any]:
        return list_integrations(store)

    @router.post("/integrations", status_code=201)
    def _create_int(payload: IntegrationConfig) -> Dict[str, Any]:
        try:
            return configure_integration(store, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/integrations/{integration_id}/test")
    def _test_int(integration_id: str) -> Dict[str, Any]:
        try:
            return test_integration(store, integration_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.delete("/integrations/{integration_id}")
    def _delete_int(integration_id: str) -> Dict[str, Any]:
        try:
            return delete_integration(store, integration_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/audit")
    def _audit(action: Optional[str] = None, resource_id: Optional[str] = None, limit: int = Query(default=100, ge=1, le=1000)) -> Dict[str, Any]:
        return list_audit_events(store, action=action, resource_id=resource_id, limit=limit)

    @router.get("/audit/export")
    def _audit_export(format: str = "jsonl") -> Dict[str, Any]:
        return export_audit_log(store, fmt=format)

    @router.get("/retention")
    def _get_retention() -> Dict[str, Any]:
        return get_retention_policy(store)

    @router.patch("/retention")
    def _patch_retention(updates: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return update_retention_policy(store, updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/metrics")
    def _metrics() -> Dict[str, Any]:
        return get_metrics(store)

    return router
