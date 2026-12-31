# MeetScribe Deployment Guide

## Local Development (Docker Compose)

```bash
docker compose -f infra/docker-compose.yml up --build
```

- API: `http://localhost:8000` (`/health`, `/ready`, `/docs`)
- UI: `http://localhost:5173`

## Standalone Python Server

```bash
pip install fastapi pydantic httpx uvicorn
PYTHONPATH=src uvicorn meetscribe.api.app:create_app --factory --host 0.0.0.0 --port 8000
```

## Kubernetes

Apply the baseline manifest (or template via `infra/helm/values.yaml`):

```bash
kubectl apply -f infra/k8s/deployment.yaml
```

Ensure a `meetscribe-secrets` Secret containing `api-key` is provisioned in the target namespace before enabling external ingress.

## Verification Checklist

1. Confirm `GET /health` returns `{"status": "ok"}`.
2. Confirm `GET /ready` returns `{"status": "ready"}`.
3. Verify unauthenticated requests to `/api/v1/meetings` return `401` when API keys are configured.
4. Confirm CI passes both backend (`pytest`) and frontend (`npm run typecheck && npm test`).
