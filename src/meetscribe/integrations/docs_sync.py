"""Notion and Confluence markdown sync formatters and integration adapter."""

from __future__ import annotations

import html
from typing import Any

from meetscribe.integrations.base import (
    AdapterConfig,
    BaseIntegrationAdapter,
    IntegrationContext,
)


def render_meeting_markdown(
    context: IntegrationContext, include_frontmatter: bool = True
) -> str:
    """Render a meeting recap into canonical Markdown."""
    date_iso = context.started_at.strftime("%Y-%m-%d")
    lines: list[str] = []
    if include_frontmatter:
        lines.extend(
            [
                "---",
                f"meeting_id: {context.meeting_id}",
                f"title: \"{context.title.replace(chr(34), chr(39))}\"",
                f"date: {date_iso}",
                f"duration_minutes: {context.duration_minutes}",
                f"participants: [{', '.join(context.participants)}]",
                "---",
                "",
            ]
        )

    lines.extend(
        [
            f"# {context.title}",
            "",
            f"**Date:** {date_iso}  ",
            f"**Duration:** {context.duration_minutes} minutes  ",
            f"**Participants:** {', '.join(context.participants) or 'None listed'}",
            "",
            "## Summary",
            "",
            context.summary.strip() or "No summary generated.",
        ]
    )
    if context.key_topics:
        lines.extend(["", "## Topics", ""])
        lines.extend(f"- {topic}" for topic in context.key_topics)
    if context.decisions:
        lines.extend(["", "## Decisions", ""])
        for decision in context.decisions:
            suffix = f" ({decision.owner})" if decision.owner else ""
            lines.append(f"- {decision.summary}{suffix}")
    if context.action_items:
        lines.extend(["", "## Action Items", ""])
        for item in context.action_items:
            mark = "x" if item.status.lower() == "done" else " "
            due = f" (due {item.due_date})" if item.due_date else ""
            lines.append(f"- [{mark}] {item.title} — {item.assignee}{due}")
    if context.transcript_url:
        lines.extend(["", f"> Full transcript: {context.transcript_url}"])
    return "\n".join(lines) + "\n"


def _notion_rich_text(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": {"content": text[:2000]}}]


def markdown_to_notion_blocks(markdown: str) -> list[dict[str, Any]]:
    """Convert a focused subset of Markdown into Notion API block objects."""
    blocks: list[dict[str, Any]] = []
    in_frontmatter = False
    for idx, raw_line in enumerate(markdown.splitlines()):
        stripped = raw_line.strip()
        if idx == 0 and stripped == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
            continue
        if not stripped:
            continue
        if stripped.startswith("### "):
            blocks.append(
                {"object": "block", "type": "heading_3", "heading_3": {"rich_text": _notion_rich_text(stripped[4:])}}
            )
        elif stripped.startswith("## "):
            blocks.append(
                {"object": "block", "type": "heading_2", "heading_2": {"rich_text": _notion_rich_text(stripped[3:])}}
            )
        elif stripped.startswith("# "):
            blocks.append(
                {"object": "block", "type": "heading_1", "heading_1": {"rich_text": _notion_rich_text(stripped[2:])}}
            )
        elif stripped.startswith(("- [ ] ", "- [x] ", "- [X] ")):
            checked = stripped[3].lower() == "x"
            blocks.append(
                {
                    "object": "block",
                    "type": "to_do",
                    "to_do": {
                        "rich_text": _notion_rich_text(stripped[6:]),
                        "checked": checked,
                    },
                }
            )
        elif stripped.startswith("- "):
            blocks.append(
                {
                    "object": "block",
                    "type": "bulleted_list_item",
                    "bulleted_list_item": {"rich_text": _notion_rich_text(stripped[2:])},
                }
            )
        elif stripped.startswith("> "):
            blocks.append(
                {"object": "block", "type": "quote", "quote": {"rich_text": _notion_rich_text(stripped[2:])}}
            )
        else:
            blocks.append(
                {"object": "block", "type": "paragraph", "paragraph": {"rich_text": _notion_rich_text(stripped)}}
            )
    return blocks


def markdown_to_confluence_storage(markdown: str) -> str:
    """Convert Markdown lines into Confluence Storage Format XHTML."""
    esc = html.escape
    parts: list[str] = []
    in_list = False
    in_frontmatter = False

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            parts.append("</ul>")
            in_list = False

    for idx, raw_line in enumerate(markdown.splitlines()):
        stripped = raw_line.strip()
        if idx == 0 and stripped == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
            continue
        if not stripped:
            close_list()
            continue
        if stripped.startswith("### "):
            close_list()
            parts.append(f"<h3>{esc(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            close_list()
            parts.append(f"<h2>{esc(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            close_list()
            parts.append(f"<h1>{esc(stripped[2:])}</h1>")
        elif stripped.startswith("- "):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li>{esc(stripped[2:])}</li>")
        elif stripped.startswith("> "):
            close_list()
            parts.append(f"<blockquote><p>{esc(stripped[2:])}</p></blockquote>")
        else:
            close_list()
            parts.append(f"<p>{esc(stripped)}</p>")

    close_list()
    return "\n".join(parts)


def build_notion_page_payload(
    context: IntegrationContext,
    database_id: str,
) -> dict[str, Any]:
    """Build a Notion `/v1/pages` payload for a meeting recap."""
    md = render_meeting_markdown(context, include_frontmatter=False)
    return {
        "parent": {"database_id": database_id},
        "properties": {
            "Name": {"title": _notion_rich_text(context.title)},
            "Date": {"date": {"start": context.started_at.strftime("%Y-%m-%d")}},
            "Meeting ID": {"rich_text": _notion_rich_text(context.meeting_id)},
        },
        "children": markdown_to_notion_blocks(md)[:100],
    }


def build_confluence_page_payload(
    context: IntegrationContext,
    space_key: str,
    parent_id: str | None = None,
) -> dict[str, Any]:
    """Build a Confluence REST API page creation payload."""
    md = render_meeting_markdown(context, include_frontmatter=False)
    payload: dict[str, Any] = {
        "type": "page",
        "title": f"{context.title} ({context.started_at.strftime('%Y-%m-%d')})",
        "space": {"key": space_key},
        "body": {
            "storage": {
                "value": markdown_to_confluence_storage(md),
                "representation": "storage",
            }
        },
    }
    if parent_id:
        payload["ancestors"] = [{"id": parent_id}]
    return payload


class DocsSyncAdapter(BaseIntegrationAdapter):
    """Integration adapter exporting meeting notes to Notion or Confluence."""

    adapter_name = "docs_sync"

    def validate_config(self, config: AdapterConfig) -> list[str]:
        errors = super().validate_config(config)
        provider = str(config.settings.get("provider", "notion")).lower()
        if provider == "notion" and not config.settings.get("database_id"):
            errors.append("Notion docs_sync requires settings['database_id']")
        elif provider == "confluence" and not config.settings.get("space_key"):
            errors.append("Confluence docs_sync requires settings['space_key']")
        elif provider not in {"notion", "confluence"}:
            errors.append(f"Unsupported docs_sync provider: {provider!r}")
        return errors

    def format_payload(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> dict[str, Any]:
        provider = str(config.settings.get("provider", "notion")).lower()
        if provider == "confluence":
            return build_confluence_page_payload(
                context=context,
                space_key=str(config.settings["space_key"]),
                parent_id=config.settings.get("parent_id"),
            )
        return build_notion_page_payload(
            context=context,
            database_id=str(config.settings["database_id"]),
        )
