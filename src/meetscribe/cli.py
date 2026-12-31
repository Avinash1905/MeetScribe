"""Command-line interface for MeetScribe."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, List, Optional, Sequence

from meetscribe.api.app import create_app
from meetscribe.api.client import MeetScribeClient

try:
    import uvicorn

    HAS_UVICORN = True
except ImportError:  # pragma: no cover
    uvicorn = None  # type: ignore[assignment]
    HAS_UVICORN = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meetscribe", description="MeetScribe meeting intelligence CLI")
    parser.add_argument("--base-url", default=None, help="Remote MeetScribe API base URL")
    parser.add_argument("--api-key", default=None, help="API key for authenticated requests")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print CLI version")

    serve_p = sub.add_parser("serve", help="Run the MeetScribe API server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--reload", action="store_true")

    meetings_p = sub.add_parser("meetings", help="Manage meetings")
    meetings_sub = meetings_p.add_subparsers(dest="meetings_cmd", required=True)
    meetings_sub.add_parser("list", help="List meetings")
    create_p = meetings_sub.add_parser("create", help="Create a meeting")
    create_p.add_argument("title", help="Meeting title")
    create_p.add_argument("--tag", action="append", dest="tags", default=[])
    get_p = meetings_sub.add_parser("get", help="Show a meeting")
    get_p.add_argument("meeting_id")
    del_p = meetings_sub.add_parser("delete", help="Delete a meeting")
    del_p.add_argument("meeting_id")

    upload_p = sub.add_parser("upload", help="Attach audio metadata or transcript text to a meeting")
    upload_p.add_argument("meeting_id")
    upload_p.add_argument("filename")
    upload_p.add_argument("--transcript", default=None, help="Inline transcript text")

    transcript_p = sub.add_parser("transcript", help="Fetch meeting transcript")
    transcript_p.add_argument("meeting_id")

    export_p = sub.add_parser("export", help="Export meeting transcript")
    export_p.add_argument("meeting_id")
    export_p.add_argument("--format", default="vtt", choices=("json", "vtt", "srt", "md"))

    summarize_p = sub.add_parser("summarize", help="Generate or display meeting summary")
    summarize_p.add_argument("meeting_id")
    summarize_p.add_argument("--regenerate", action="store_true")

    search_p = sub.add_parser("search", help="Search meeting transcripts")
    search_p.add_argument("query")
    search_p.add_argument("--limit", type=int, default=10)

    actions_p = sub.add_parser("actions", help="Manage action items")
    actions_sub = actions_p.add_subparsers(dest="actions_cmd", required=True)
    list_act_p = actions_sub.add_parser("list", help="List action items")
    list_act_p.add_argument("--meeting-id", default=None)
    list_act_p.add_argument("--status", default=None)
    add_act_p = actions_sub.add_parser("add", help="Create action item")
    add_act_p.add_argument("meeting_id")
    add_act_p.add_argument("title")
    add_act_p.add_argument("--owner", default="unassigned")
    add_act_p.add_argument("--priority", default="medium", choices=("low", "medium", "high"))
    done_act_p = actions_sub.add_parser("done", help="Mark action item done")
    done_act_p.add_argument("item_id")

    audit_p = sub.add_parser("audit", help="View audit events")
    audit_p.add_argument("--limit", type=int, default=50)

    return parser


def _emit(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    if isinstance(payload, dict):
        print(json.dumps(payload, indent=2))
    else:
        print(str(payload))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "version":
        _emit({"service": "meetscribe", "version": "0.1.0"}, args.as_json)
        return 0

    if args.command == "serve":
        if not HAS_UVICORN:
            print("Error: uvicorn is not installed. Install with `pip install uvicorn fastapi`.", file=sys.stderr)
            return 1
        app = create_app()
        uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
        return 0

    client = MeetScribeClient(base_url=args.base_url, api_key=args.api_key)

    if args.command == "meetings":
        if args.meetings_cmd == "list":
            result = client.list_meetings()
        elif args.meetings_cmd == "create":
            result = client.create_meeting(args.title, tags=args.tags)
        elif args.meetings_cmd == "get":
            result = client.get_meeting(args.meeting_id)
        else:
            result = client.delete_meeting(args.meeting_id)
    elif args.command == "upload":
        result = client.upload_audio(args.meeting_id, args.filename, transcript_text=args.transcript)
    elif args.command == "transcript":
        result = client.get_transcript(args.meeting_id)
    elif args.command == "export":
        result = client.export_transcript(args.meeting_id, fmt=args.format)
    elif args.command == "summarize":
        result = client.get_summary(args.meeting_id, regenerate=args.regenerate)
    elif args.command == "search":
        result = client.search(args.query, limit=args.limit)
    elif args.command == "actions":
        if args.actions_cmd == "list":
            result = client.list_action_items(meeting_id=args.meeting_id, status=args.status)
        elif args.actions_cmd == "add":
            result = client.create_action_item(args.meeting_id, args.title, owner=args.owner, priority=args.priority)
        else:
            result = client.update_action_item(args.item_id, status="done")
    elif args.command == "audit":
        result = client.list_audit_events(limit=args.limit)
    else:  # pragma: no cover
        parser.print_help()
        return 2

    _emit(result, args.as_json)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
