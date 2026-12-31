"""Slack Block Kit recap formatter and integration adapter."""

from __future__ import annotations

from typing import Any

from meetscribe.integrations.base import (
    AdapterConfig,
    BaseIntegrationAdapter,
    IntegrationContext,
)

SLACK_MAX_BLOCKS = 50
SLACK_MAX_TEXT = 2900
SLACK_HEADER_MAX = 150


def escape_mrkdwn(text: str) -> str:
    """Escape Slack mrkdwn special characters."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def truncate_text(text: str, max_len: int) -> str:
    """Truncate text cleanly to fit Slack field constraints."""
    cleaned = text.strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(0, max_len - 3)].rstrip() + "..."


def _section(mrkdwn_text: str) -> dict[str, Any]:
    return {
        "type": "section",
        "text": {"type": "mrkdwn", "text": truncate_text(mrkdwn_text, SLACK_MAX_TEXT)},
    }


def _header(title: str) -> dict[str, Any]:
    return {
        "type": "header",
        "text": {
            "type": "plain_text",
            "text": truncate_text(title, SLACK_HEADER_MAX),
            "emoji": True,
        },
    }


def _divider() -> dict[str, Any]:
    return {"type": "divider"}


def _context_elements(items: list[str]) -> dict[str, Any]:
    return {
        "type": "context",
        "elements": [{"type": "mrkdwn", "text": truncate_text(item, 500)} for item in items[:10]],
    }


def build_slack_recap_blocks(
    context: IntegrationContext,
    max_action_items: int = 10,
    max_decisions: int = 8,
    include_topics: bool = True,
) -> list[dict[str, Any]]:
    """Construct a Slack Block Kit message array summarizing a meeting."""
    blocks: list[dict[str, Any]] = []
    blocks.append(_header(f"Meeting Recap: {context.title}"))

    date_str = context.started_at.strftime("%Y-%m-%d %H:%M UTC")
    meta_parts = [
        f"*When:* {date_str}",
        f"*Duration:* {context.duration_minutes}m",
        f"*Attendees:* {len(context.participants)}",
    ]
    if context.organizer:
        meta_parts.append(f"*Organizer:* {escape_mrkdwn(context.organizer)}")
    blocks.append(_context_elements(meta_parts))

    if context.participants:
        names = ", ".join(escape_mrkdwn(p) for p in context.participants[:12])
        extra = len(context.participants) - 12
        if extra > 0:
            names += f" (+{extra} more)"
        blocks.append(_context_elements([f"*Participants:* {names}"]))

    blocks.append(_divider())
    summary_body = escape_mrkdwn(context.summary) if context.summary.strip() else "_No summary generated._"
    blocks.append(_section(f"*Summary*\n{summary_body}"))

    if include_topics and context.key_topics:
        topic_chips = " · ".join(f"`{escape_mrkdwn(t)}`" for t in context.key_topics[:8])
        blocks.append(_context_elements([f"*Topics:* {topic_chips}"]))

    if context.decisions:
        lines = ["*Key Decisions*"]
        for decision in context.decisions[:max_decisions]:
            owner_suffix = f" _(owner: {escape_mrkdwn(decision.owner)})_" if decision.owner else ""
            lines.append(f"• {escape_mrkdwn(decision.summary)}{owner_suffix}")
        blocks.append(_section("\n".join(lines)))

    if context.action_items:
        blocks.append(_divider())
        lines = ["*Action Items*"]
        for item in context.action_items[:max_action_items]:
            due = f" · due `{item.due_date}`" if item.due_date else ""
            prio = f"[{item.priority.upper()}] " if item.priority.lower() in {"high", "urgent", "p0", "p1"} else ""
            lines.append(
                f"• {prio}*{escape_mrkdwn(item.title)}* — {escape_mrkdwn(item.assignee)}{due}"
            )
        remaining = len(context.action_items) - max_action_items
        if remaining > 0:
            lines.append(f"_...and {remaining} more action item(s)._")
        blocks.append(_section("\n".join(lines)))

    buttons: list[dict[str, Any]] = []
    if context.transcript_url:
        buttons.append(
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "View Transcript", "emoji": True},
                "url": context.transcript_url,
                "action_id": "meetscribe_view_transcript",
            }
        )
    if context.recording_url:
        buttons.append(
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "Open Recording", "emoji": True},
                "url": context.recording_url,
                "action_id": "meetscribe_open_recording",
            }
        )
    if buttons:
        blocks.append({"type": "actions", "elements": buttons})

    if len(blocks) > SLACK_MAX_BLOCKS:
        blocks = blocks[: SLACK_MAX_BLOCKS - 1] + [
            _context_elements([f"_Recap truncated for meeting `{context.meeting_id}`._"])
        ]
    return blocks


def build_slack_fallback_text(context: IntegrationContext) -> str:
    """Create a plain-text fallback notification string for Slack clients."""
    return (
        f"Meeting Recap: {context.title} "
        f"({context.duration_minutes}m, {len(context.action_items)} action item(s))"
    )


class SlackRecapAdapter(BaseIntegrationAdapter):
    """Integration adapter emitting Slack Block Kit webhook payloads."""

    adapter_name = "slack"

    def validate_config(self, config: AdapterConfig) -> list[str]:
        """Validate Slack channel or webhook URL configuration."""
        errors = super().validate_config(config)
        channel = config.settings.get("channel")
        if not config.endpoint and not channel:
            errors.append("Slack requires either config.endpoint or settings['channel']")
        return errors

    def format_payload(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> dict[str, Any]:
        """Format `context` as a Slack chat.postMessage / incoming webhook payload."""
        max_actions = int(config.settings.get("max_action_items", 10))
        max_decisions = int(config.settings.get("max_decisions", 8))
        blocks = build_slack_recap_blocks(
            context,
            max_action_items=max_actions,
            max_decisions=max_decisions,
            include_topics=bool(config.settings.get("include_topics", True)),
        )
        payload: dict[str, Any] = {
            "text": build_slack_fallback_text(context),
            "blocks": blocks,
            "unfurl_links": False,
        }
        if config.settings.get("channel"):
            payload["channel"] = str(config.settings["channel"])
        if config.settings.get("thread_ts"):
            payload["thread_ts"] = str(config.settings["thread_ts"])
        if config.settings.get("username"):
            payload["username"] = str(config.settings["username"])
        return payload
