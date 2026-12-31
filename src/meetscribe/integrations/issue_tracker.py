"""Jira REST v3 and Linear GraphQL action-item payload builders."""

from __future__ import annotations

from typing import Any, Mapping

from meetscribe.integrations.base import (
    ActionItem,
    AdapterConfig,
    BaseIntegrationAdapter,
    IntegrationContext,
)

_JIRA_PRIORITY_MAP = {
    "urgent": "Highest",
    "critical": "Highest",
    "p0": "Highest",
    "high": "High",
    "p1": "High",
    "medium": "Medium",
    "normal": "Medium",
    "p2": "Medium",
    "low": "Low",
    "p3": "Low",
}

_LINEAR_PRIORITY_MAP = {
    "urgent": 1,
    "critical": 1,
    "p0": 1,
    "high": 2,
    "p1": 2,
    "medium": 3,
    "normal": 3,
    "p2": 3,
    "low": 4,
    "p3": 4,
}

_LINEAR_ISSUE_CREATE_MUTATION = """
mutation IssueCreate($input: IssueCreateInput!) {
  issueCreate(input: $input) {
    success
    issue {
      id
      identifier
      url
    }
  }
}
""".strip()


def _adf_paragraph(text: str) -> dict[str, Any]:
    return {
        "type": "paragraph",
        "content": [{"type": "text", "text": text}],
    }


def _build_adf_description(item: ActionItem, context: IntegrationContext) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = [
        _adf_paragraph(
            f"Captured from meeting '{context.title}' ({context.meeting_id}) "
            f"on {context.started_at.strftime('%Y-%m-%d')}."
        )
    ]
    if item.description:
        nodes.append(_adf_paragraph(item.description))
    if item.source_quote:
        nodes.append(
            {
                "type": "blockquote",
                "content": [_adf_paragraph(f'"{item.source_quote}"')],
            }
        )
    if context.transcript_url:
        nodes.append(
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Transcript: "},
                    {
                        "type": "text",
                        "text": context.transcript_url,
                        "marks": [{"type": "link", "attrs": {"href": context.transcript_url}}],
                    },
                ],
            }
        )
    return {"type": "doc", "version": 1, "content": nodes}


def build_jira_issue_payload(
    item: ActionItem,
    context: IntegrationContext,
    project_key: str,
    issue_type: str = "Task",
    account_map: Mapping[str, str] | None = None,
    default_labels: tuple[str, ...] = ("meetscribe",),
) -> dict[str, Any]:
    """Build a single Jira REST v3 issue creation payload."""
    if not project_key:
        raise ValueError("Jira project_key is required")
    priority_name = _JIRA_PRIORITY_MAP.get(item.priority.lower(), "Medium")
    labels = list(dict.fromkeys([*default_labels, *item.labels]))
    fields: dict[str, Any] = {
        "project": {"key": project_key},
        "issuetype": {"name": issue_type},
        "summary": item.title[:255],
        "description": _build_adf_description(item, context),
        "priority": {"name": priority_name},
        "labels": labels,
    }
    if item.due_date:
        fields["duedate"] = item.due_date
    if account_map and item.assignee in account_map:
        fields["assignee"] = {"accountId": account_map[item.assignee]}
    return {"fields": fields}


def build_linear_issue_payload(
    item: ActionItem,
    context: IntegrationContext,
    team_id: str,
    user_map: Mapping[str, str] | None = None,
    label_ids: list[str] | None = None,
    state_id: str | None = None,
) -> dict[str, Any]:
    """Build a Linear GraphQL `issueCreate` request payload."""
    if not team_id:
        raise ValueError("Linear team_id is required")
    desc_lines = [
        f"From meeting **{context.title}** (`{context.meeting_id}`)",
    ]
    if item.description:
        desc_lines.append("")
        desc_lines.append(item.description)
    if item.source_quote:
        desc_lines.append("")
        desc_lines.append(f"> {item.source_quote}")
    if context.transcript_url:
        desc_lines.append("")
        desc_lines.append(f"[View transcript]({context.transcript_url})")

    issue_input: dict[str, Any] = {
        "teamId": team_id,
        "title": item.title,
        "description": "\n".join(desc_lines),
        "priority": _LINEAR_PRIORITY_MAP.get(item.priority.lower(), 3),
    }
    if item.due_date:
        issue_input["dueDate"] = item.due_date
    if user_map and item.assignee in user_map:
        issue_input["assigneeId"] = user_map[item.assignee]
    if label_ids:
        issue_input["labelIds"] = list(label_ids)
    if state_id:
        issue_input["stateId"] = state_id

    return {
        "query": _LINEAR_ISSUE_CREATE_MUTATION,
        "variables": {"input": issue_input},
    }


def _select_items(
    context: IntegrationContext, settings: Mapping[str, Any]
) -> list[ActionItem]:
    include_done = bool(settings.get("include_done", False))
    items = [
        item
        for item in context.action_items
        if include_done or item.status.lower() not in {"done", "closed", "cancelled"}
    ]
    return items


class JiraIssueAdapter(BaseIntegrationAdapter):
    """Integration adapter exporting action items as Jira bulk issue payloads."""

    adapter_name = "jira"

    def validate_config(self, config: AdapterConfig) -> list[str]:
        errors = super().validate_config(config)
        if not config.settings.get("project_key"):
            errors.append("Jira requires settings['project_key']")
        return errors

    def format_payload(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> dict[str, Any]:
        project_key = str(config.settings["project_key"])
        issue_type = str(config.settings.get("issue_type", "Task"))
        account_map = config.settings.get("account_map") or {}
        labels = tuple(config.settings.get("default_labels", ("meetscribe",)))
        updates = [
            build_jira_issue_payload(
                item=item,
                context=context,
                project_key=project_key,
                issue_type=issue_type,
                account_map=account_map,
                default_labels=labels,
            )
            for item in _select_items(context, config.settings)
        ]
        return {"issueUpdates": updates}


class LinearIssueAdapter(BaseIntegrationAdapter):
    """Integration adapter exporting action items as Linear GraphQL requests."""

    adapter_name = "linear"

    def validate_config(self, config: AdapterConfig) -> list[str]:
        errors = super().validate_config(config)
        if not config.settings.get("team_id"):
            errors.append("Linear requires settings['team_id']")
        return errors

    def format_payload(
        self, context: IntegrationContext, config: AdapterConfig
    ) -> dict[str, Any]:
        team_id = str(config.settings["team_id"])
        user_map = config.settings.get("user_map") or {}
        label_ids = list(config.settings.get("label_ids", ())) or None
        state_id = config.settings.get("state_id")
        mutations = [
            build_linear_issue_payload(
                item=item,
                context=context,
                team_id=team_id,
                user_map=user_map,
                label_ids=label_ids,
                state_id=str(state_id) if state_id else None,
            )
            for item in _select_items(context, config.settings)
        ]
        return {"mutations": mutations}
