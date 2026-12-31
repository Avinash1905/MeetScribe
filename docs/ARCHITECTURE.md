# MeetScribe Architecture

MeetScribe turns meeting recordings and transcripts into searchable knowledge, structured summaries, speaker analytics, and trackable action items.

## High-Level Flow

```
Audio / Transcript
        │
        ▼
  Ingestion & Diarization  ──►  Segment Store (MeetScribeStore)
                                      │
           ┌──────────────────────────┼──────────────────────────┐
           ▼                          ▼                          ▼
  Summary & Topics           Action Item Tracker        BM25 Search Index
           │                          │                          │
           └──────────────────────────┼──────────────────────────┘
                                      ▼
                     FastAPI / Fallback HTTP Layer + SDK + CLI
                                      │
                                      ▼
                          React + TypeScript Web UI
```

## Layers

1. **Middleware & App Factory (`meetscribe.api.middleware`, `meetscribe.api.app`)**
   - Propagates `X-Request-ID` and `X-Response-Time-Ms`.
   - Applies strict HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control`).
   - Enforces constant-time API key checks (`X-API-Key` or `Authorization: Bearer`) and thread-safe token-bucket rate limiting.
   - Falls back to `MeetScribeFallbackApp` when `fastapi` is absent so core logic and unit tests run with the Python standard library alone.

2. **Schemas (`meetscribe.api.schemas`)**
   - Uses Pydantic models when installed, otherwise typed `@dataclass` fallbacks exposing `.to_dict()`.

3. **Route Modules**
   - `routes_meetings.py`: CRUD, audio upload, speaker-turn parsing, transcript export (`json`, `vtt`, `srt`, `md`).
   - `routes_insights.py`: extractive summaries, decision detection, keyword topic extraction, speaker talk-time stats, action items CRUD, BM25 keyword search.
   - `routes_admin.py`: integration configs (Slack, webhook, ICS, Jira, Linear), audit trail export (`jsonl`, `json`), retention policies, and metrics.

4. **Client & CLI (`meetscribe.api.client`, `meetscribe.cli`)**
   - `MeetScribeClient` operates either over HTTP (`httpx` with `urllib` fallback) or directly against an in-process `MeetScribeStore`.
   - `meetscribe` CLI supports `serve`, `meetings`, `upload`, `transcript`, `export`, `summarize`, `search`, `actions`, `audit`, and `version`.

5. **Frontend (`frontend/`)**
   - React 18 + TypeScript + Vite workspace tested with Vitest and React Testing Library.
   - Typed `MeetScribeApi` wrapper drives `UploadAudio`, `MeetingList`, `SummaryPanel`, `SpeakerStats`, `ActionItems`, and `TranscriptView`.

## Guarded Optional Dependencies

All heavy or runtime-only Python packages (`fastapi`, `pydantic`, `httpx`, `uvicorn`) are imported inside `try ... except ImportError` guards. Core business logic, schemas, client local mode, and tests stay fully executable in minimal environments.
