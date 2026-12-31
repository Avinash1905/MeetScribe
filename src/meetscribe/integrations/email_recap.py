"""Multipart plain-text and HTML meeting recap email composer."""

from __future__ import annotations

from email.message import EmailMessage
import html
from typing import Any, Sequence

from meetscribe.integrations.base import (
    AdapterConfig,
    BaseIntegrationAdapter,
    IntegrationContext,
)


def render_plain_text_recap(context: IntegrationContext) -> str:
    """Render a clean plain-text email recap."""
    date_str = context.started_at.strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"MEETING RECAP: {context.title}",
        "=" * min(60, len(context.title) + 15),
        f"Date: {date_str}",
        f"Duration: {context.duration_minutes} minutes",
        f"Participants: {', '.join(context.participants) or 'None listed'}",
        "",
        "SUMMARY",
        "-------",
        context.summary.strip() or "No summary was generated.",
    ]
    if context.decisions:
        lines.extend(["", "DECISIONS", "---------"])
        for decision in context.decisions:
            owner = f" (owner: {decision.owner})" if decision.owner else ""
            lines.append(f"* {decision.summary}{owner}")
    if context.action_items:
        lines.extend(["", "ACTION ITEMS", "------------"])
        for item in context.action_items:
            due = f" [due {item.due_date}]" if item.due_date else ""
            lines.append(f"[ ] {item.title} - {item.assignee}{due}")
    if context.transcript_url:
        lines.extend(["", f"Full transcript: {context.transcript_url}"])
    if context.recording_url:
        lines.append(f"Recording: {context.recording_url}")
    return "\n".join(lines) + "\n"


def render_html_recap(context: IntegrationContext) -> str:
    """Render an inline-styled HTML email recap with escaped fields."""
    esc = html.escape
    date_str = esc(context.started_at.strftime("%Y-%m-%d %H:%M UTC"))
    title_html = esc(context.title)
    summary_html = esc(context.summary.strip() or "No summary was generated.").replace(
        "\n", "<br>"
    )
    participants_html = esc(", ".join(context.participants) or "None listed")

    decisions_block = ""
    if context.decisions:
        rows = []
        for decision in context.decisions:
            owner = (
                f' <span style="color:#6b7280;">({esc(decision.owner)})</span>'
                if decision.owner
                else ""
            )
            rows.append(f"<li style=\"margin-bottom:6px;\">{esc(decision.summary)}{owner}</li>")
        decisions_block = (
            "<h2 style=\"font-size:16px;color:#111827;margin:20px 0 8px;\">Decisions</h2>"
            f"<ul style=\"padding-left:20px;margin:0;color:#374151;\">{''.join(rows)}</ul>"
        )

    actions_block = ""
    if context.action_items:
        rows = []
        for item in context.action_items:
            due = esc(item.due_date) if item.due_date else "—"
            rows.append(
                "<tr>"
                f"<td style=\"padding:8px;border-bottom:1px solid #e5e7eb;\">{esc(item.title)}</td>"
                f"<td style=\"padding:8px;border-bottom:1px solid #e5e7eb;\">{esc(item.assignee)}</td>"
                f"<td style=\"padding:8px;border-bottom:1px solid #e5e7eb;\">{due}</td>"
                f"<td style=\"padding:8px;border-bottom:1px solid #e5e7eb;\">{esc(item.priority.upper())}</td>"
                "</tr>"
            )
        actions_block = (
            "<h2 style=\"font-size:16px;color:#111827;margin:20px 0 8px;\">Action Items</h2>"
            "<table style=\"width:100%;border-collapse:collapse;font-size:14px;color:#374151;\">"
            "<thead><tr style=\"background:#f3f4f6;text-align:left;\">"
            "<th style=\"padding:8px;\">Task</th>"
            "<th style=\"padding:8px;\">Owner</th>"
            "<th style=\"padding:8px;\">Due</th>"
            "<th style=\"padding:8px;\">Priority</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        )

    links: list[str] = []
    if context.transcript_url:
        links.append(
            f'<a href="{esc(context.transcript_url, quote=True)}" '
            'style="display:inline-block;padding:8px 14px;background:#2563eb;color:#ffffff;'
            'text-decoration:none;border-radius:6px;margin-right:8px;">View Transcript</a>'
        )
    if context.recording_url:
        links.append(
            f'<a href="{esc(context.recording_url, quote=True)}" '
            'style="display:inline-block;padding:8px 14px;background:#f3f4f6;color:#111827;'
            'text-decoration:none;border-radius:6px;">Open Recording</a>'
        )
    links_block = f'<div style="margin-top:20px;">{"".join(links)}</div>' if links else ""

    return (
        "<!DOCTYPE html>"
        "<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>Meeting Recap: {title_html}</title></head>"
        "<body style=\"font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:#f9fafb;padding:24px;\">"
        "<div style=\"max-width:640px;margin:0 auto;background:#ffffff;border:1px solid #e5e7eb;"
        "border-radius:8px;padding:24px;\">"
        f"<h1 style=\"font-size:20px;color:#111827;margin:0 0 8px;\">Meeting Recap: {title_html}</h1>"
        f"<p style=\"font-size:13px;color:#6b7280;margin:0 0 16px;\">{date_str} &middot; "
        f"{context.duration_minutes} min &middot; {participants_html}</p>"
        "<h2 style=\"font-size:16px;color:#111827;margin:16px 0 8px;\">Summary</h2>"
        f"<p style=\"font-size:14px;line-height:1.5;color:#374151;margin:0;\">{summary_html}</p>"
        f"{decisions_block}{actions_block}{links_block}"
        "</div></body></html>"
    )


def compose_recap_email(
    context: IntegrationContext,
    sender: str,
    recipients: Sequence[str],
    cc: Sequence[str] = (),
    reply_to: str = "",
    subject_prefix: str = "[MeetScribe]",
) -> EmailMessage:
    """Build a multipart MIME `EmailMessage` containing text and HTML recaps."""
    if not sender:
        raise ValueError("sender email address is required")
    if not recipients:
        raise ValueError("at least one recipient is required")

    msg = EmailMessage()
    prefix = f"{subject_prefix.strip()} " if subject_prefix.strip() else ""
    msg["Subject"] = f"{prefix}Recap: {context.title}"
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    if cc:
        msg["Cc"] = ", ".join(cc)
    if reply_to:
        msg["Reply-To"] = reply_to
    msg["X-MeetScribe-Meeting-ID"] = context.meeting_id

    msg.set_content(render_plain_text_recap(context))
    msg.add_alternative(render_html_recap(context), subtype="html")
    return msg


class EmailRecapAdapter(BaseIntegrationAdapter):
    """Integration adapter producing multipart email recap payloads."""

    adapter_name = "email_recap"

    def validate_config(self, config: AdapterConfig) -> list[str]:
        errors = super().validate_config(config)
        if not config.settings.get("sender"):
            errors.append("email_recap requires settings['sender']")
        recipients = config.settings.get("recipients") or ()
        if not recipients:
            errors.append("email_recap requires non-empty settings['recipients']")
        return errors

    def format_payload(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> dict[str, Any]:
        sender = str(config.settings["sender"])
        recipients = list(config.settings["recipients"])
        cc = list(config.settings.get("cc", ()))
        reply_to = str(config.settings.get("reply_to", ""))
        prefix = str(config.settings.get("subject_prefix", "[MeetScribe]"))
        message = compose_recap_email(
            context=context,
            sender=sender,
            recipients=recipients,
            cc=cc,
            reply_to=reply_to,
            subject_prefix=prefix,
        )
        return {
            "from": sender,
            "to": recipients,
            "cc": cc,
            "subject": str(message["Subject"]),
            "text_body": render_plain_text_recap(context),
            "html_body": render_html_recap(context),
            "raw_mime": message.as_string(),
        }
