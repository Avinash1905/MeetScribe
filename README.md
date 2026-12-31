# MeetScribe

An AI meeting intelligence platform for audio/transcript ingestion, speaker diarization, topic segmentation, extractive & abstractive summarization, action-item & decision extraction, calendar/CRM sync, searchable meeting memory, FastAPI backend, and React console.

## Module Layout

- `src/meetscribe/core/` — config, exceptions, domain models, logging, telemetry, registry, resilience, cache, utils
- `src/meetscribe/audio/` — WAV/MP3/VTT/SRT loaders, VAD, noise metrics, chunker, diarization & timestamps
- `src/meetscribe/transcription/` — ASR adapter, filler cleanup, punctuation, glossary, alignment & confidence
- `src/meetscribe/intelligence/` — topics, chapters, summaries, decisions, action items, questions, risks & sentiment
- `src/meetscribe/memory/` — chunking, BM25, vector store, hybrid search, entity graph & follow-up tracker
- `src/meetscribe/integrations/` — calendar, Slack, Jira/Linear, email recap, CRM notes & HMAC webhooks
- `src/meetscribe/api/` & `cli.py` — FastAPI app, schemas, REST/SSE routes, SDK client & CLI
- `frontend/` — TypeScript/React meeting console
- `tests/`, `infra/`, `.github/workflows/ci.yml`, `docs/`

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
