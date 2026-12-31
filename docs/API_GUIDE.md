# MeetScribe API Guide

Base path for versioned endpoints: `/api/v1`. Health and readiness endpoints are public.

## Authentication

When API keys are configured on `create_app(api_keys=[...])`, include one of:

- `X-API-Key: <your-key>`
- `Authorization: Bearer <your-key>`

Public paths: `/health`, `/ready`, `/docs`, `/openapi.json`.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe with store counters |
| `GET` | `/api/v1/meetings` | List meetings (`tag`, `limit`, `offset`) |
| `POST` | `/api/v1/meetings` | Create meeting |
| `GET` | `/api/v1/meetings/{id}` | Fetch meeting metadata |
| `DELETE` | `/api/v1/meetings/{id}` | Delete meeting and related records |
| `POST` | `/api/v1/meetings/{id}/audio` | Attach audio metadata / transcript text |
| `GET` | `/api/v1/meetings/{id}/transcript` | Fetch segmented transcript |
| `PATCH` | `/api/v1/meetings/{id}/transcript/{seg_id}` | Edit speaker or segment text |
| `GET` | `/api/v1/meetings/{id}/export?format=vtt` | Export (`json`, `vtt`, `srt`, `md`) |
| `POST` | `/api/v1/meetings/{id}/summary` | Generate extractive summary |
| `GET` | `/api/v1/meetings/{id}/summary` | Fetch cached or generated summary |
| `GET` | `/api/v1/meetings/{id}/speakers` | Speaker talk-time breakdown |
| `GET` | `/api/v1/actions` | List action items (`meeting_id`, `status`, `owner`) |
| `POST` | `/api/v1/actions` | Create action item |
| `PATCH` | `/api/v1/actions/{item_id}` | Update status, owner, priority, or title |
| `DELETE` | `/api/v1/actions/{item_id}` | Delete action item |
| `POST` | `/api/v1/search` | Cross-meeting BM25 search with citations |
| `GET` | `/api/v1/admin/integrations` | List outbound integrations |
| `POST` | `/api/v1/admin/integrations` | Configure integration |
| `POST` | `/api/v1/admin/integrations/{id}/test` | Health-check integration |
| `DELETE` | `/api/v1/admin/integrations/{id}` | Remove integration |
| `GET` | `/api/v1/admin/audit` | List audit events |
| `GET` | `/api/v1/admin/audit/export?format=jsonl` | Export audit events |
| `GET` | `/api/v1/admin/retention` | Read retention policy |
| `PATCH` | `/api/v1/admin/retention` | Update retention policy |
| `GET` | `/api/v1/admin/metrics` | Service counters and uptime |

## Python SDK Example

```python
from meetscribe.api.client import MeetScribeClient

client = MeetScribeClient()  # or MeetScribeClient(base_url="http://localhost:8000", api_key="...")
meeting = client.create_meeting("Weekly Sync", tags=["eng"])
client.upload_audio(
    meeting["id"],
    "sync.wav",
    transcript_text="Alice: We approved the v2 rollout.\nBob: I will update the runbook.",
)
print(client.get_summary(meeting["id"]))
print(client.search("rollout"))
```

## CLI Example

```bash
python -m meetscribe.cli serve --host 0.0.0.0 --port 8000
python -m meetscribe.cli --base-url http://localhost:8000 meetings list --json
python -m meetscribe.cli --base-url http://localhost:8000 search "rollout"
```
