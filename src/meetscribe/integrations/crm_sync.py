"""CRM call-note formatters for HubSpot and Salesforce integrations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from meetscribe.integrations.base import (
    AdapterConfig,
    BaseIntegrationAdapter,
    IntegrationContext,
)


@dataclass(frozen=True, slots=True)
class CRMDealContext:
    """Optional CRM record identifiers for associating meeting notes."""

    provider: str = "hubspot"
    account_id: str = ""
    deal_id: str = ""
    contact_ids: tuple[str, ...] = ()
    owner_id: str = ""
    call_outcome: str = "CONNECTED"
    disposition: str = "completed"
    custom_fields: Mapping[str, Any] = field(default_factory=dict)


def extract_crm_signals(context: IntegrationContext) -> dict[str, list[str]]:
    """Classify summary/action sentences into lightweight sales discovery cues."""
    buckets: dict[str, list[str]] = {
        "budget": [],
        "timeline": [],
        "risks": [],
        "next_steps": [item.title for item in context.action_items],
    }
    text_lines = [line.strip() for line in context.summary.splitlines() if line.strip()]
    for line in text_lines:
        lower = line.lower()
        if any(tok in lower for tok in ("budget", "price", "pricing", "cost", "$", "quote")):
            buckets["budget"].append(line)
        if any(tok in lower for tok in ("deadline", "timeline", "quarter", "q1", "q2", "q3", "q4", "launch")):
            buckets["timeline"].append(line)
        if any(tok in lower for tok in ("risk", "blocker", "concern", "delay", "security", "compliance")):
            buckets["risks"].append(line)
    return buckets


def format_call_note_body(context: IntegrationContext, include_signals: bool = True) -> str:
    """Build a structured plain-text CRM call note from `IntegrationContext`."""
    lines = [
        f"Call: {context.title}",
        f"Date: {context.started_at.strftime('%Y-%m-%d %H:%M UTC')} ({context.duration_minutes} min)",
        f"Participants: {', '.join(context.participants) or 'N/A'}",
        "",
        "Summary:",
        context.summary.strip() or "(no summary available)",
    ]
    if context.decisions:
        lines.extend(["", "Decisions:"])
        for d in context.decisions:
            lines.append(f"- {d.summary}")
    if context.action_items:
        lines.extend(["", "Next Steps:"])
        for item in context.action_items:
            due = f" (due {item.due_date})" if item.due_date else ""
            lines.append(f"- {item.title} [{item.assignee}]{due}")
    if include_signals:
        signals = extract_crm_signals(context)
        for label, key in (("Budget Notes", "budget"), ("Timeline Notes", "timeline"), ("Risks / Objections", "risks")):
            if signals[key]:
                lines.extend(["", f"{label}:"])
                lines.extend(f"- {entry}" for entry in signals[key])
    if context.transcript_url:
        lines.extend(["", f"Transcript: {context.transcript_url}"])
    return "\n".join(lines)


def build_hubspot_call_payload(
    context: IntegrationContext,
    deal: CRMDealContext,
) -> dict[str, Any]:
    """Build a HubSpot CRM v3 Call object creation payload."""
    timestamp_ms = int(context.started_at.timestamp() * 1000)
    properties: dict[str, Any] = {
        "hs_timestamp": str(timestamp_ms),
        "hs_call_title": context.title,
        "hs_call_body": format_call_note_body(context),
        "hs_call_duration": str(context.duration_seconds * 1000),
        "hs_call_direction": "OUTBOUND",
        "hs_call_status": "COMPLETED",
        "hs_call_disposition": deal.call_outcome,
    }
    if deal.owner_id:
        properties["hubspot_owner_id"] = deal.owner_id
    properties.update(deal.custom_fields)

    associations: list[dict[str, Any]] = []
    if deal.deal_id:
        associations.append({"to": {"id": deal.deal_id}, "type": "call_to_deal"})
    if deal.account_id:
        associations.append({"to": {"id": deal.account_id}, "type": "call_to_company"})
    for contact_id in deal.contact_ids:
        associations.append({"to": {"id": contact_id}, "type": "call_to_contact"})

    return {
        "properties": properties,
        "associations": associations,
    }


def build_salesforce_task_payload(
    context: IntegrationContext,
    deal: CRMDealContext,
) -> dict[str, Any]:
    """Build a Salesforce REST API `Task` SObject payload for a logged call."""
    payload: dict[str, Any] = {
        "Subject": f"Call: {context.title}"[:255],
        "TaskSubtype": "Call",
        "Status": "Completed",
        "Priority": "Normal",
        "ActivityDate": context.started_at.strftime("%Y-%m-%d"),
        "CallDurationInSeconds": context.duration_seconds,
        "CallDisposition": deal.call_outcome,
        "Description": format_call_note_body(context),
    }
    if deal.deal_id:
        payload["WhatId"] = deal.deal_id
    elif deal.account_id:
        payload["WhatId"] = deal.account_id
    if deal.contact_ids:
        payload["WhoId"] = deal.contact_ids[0]
    if deal.owner_id:
        payload["OwnerId"] = deal.owner_id
    payload.update(deal.custom_fields)
    return payload


class CRMSyncAdapter(BaseIntegrationAdapter):
    """Integration adapter formatting meeting notes for HubSpot or Salesforce."""

    adapter_name = "crm_sync"

    def validate_config(self, config: AdapterConfig) -> list[str]:
        errors = super().validate_config(config)
        provider = str(config.settings.get("provider", "hubspot")).lower()
        if provider not in {"hubspot", "salesforce"}:
            errors.append(f"Unsupported CRM provider: {provider!r}")
        return errors

    def format_payload(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> dict[str, Any]:
        provider = str(config.settings.get("provider", "hubspot")).lower()
        deal = CRMDealContext(
            provider=provider,
            account_id=str(config.settings.get("account_id", "")),
            deal_id=str(config.settings.get("deal_id", "")),
            contact_ids=tuple(config.settings.get("contact_ids", ())),
            owner_id=str(config.settings.get("owner_id", "")),
            call_outcome=str(config.settings.get("call_outcome", "CONNECTED")),
            custom_fields=dict(config.settings.get("custom_fields", {})),
        )
        if provider == "salesforce":
            return {
                "provider": "salesforce",
                "sobject": "Task",
                "record": build_salesforce_task_payload(context, deal),
            }
        return {
            "provider": "hubspot",
            "object": "calls",
            "record": build_hubspot_call_payload(context, deal),
        }
