# MeetScribe Security Model

## Controls Implemented

- **Constant-Time API Key Verification:** `APIKeyValidator` compares presented tokens (`X-API-Key` or `Authorization: Bearer`) with `hmac.compare_digest` to prevent timing side channels.
- **Rate Limiting:** `TokenBucketRateLimiter` bounds per-client request bursts and returns HTTP `429` with `X-Request-ID`.
- **Security Headers:** Every response includes `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(), microphone=(self), geolocation=()`, and `Cache-Control: no-store`.
- **Audit Trail:** Mutating endpoints (meetings, audio uploads, transcript edits, summaries, action items, integrations, retention updates) emit structured audit events exportable as JSON or JSONL.
- **Container Hardening:** The production Dockerfile runs as non-root user `meetscribe`, and the Kubernetes Deployment enforces `runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, and drops all Linux capabilities.

## Data Retention Defaults

| Data Class | Default Retention |
| --- | --- |
| Audio metadata/recordings | 90 days |
| Transcripts | 365 days |
| Audit logs | 730 days |
| PII redaction | Enabled |

## Reporting Vulnerabilities

Do not open public issues for suspected vulnerabilities. Contact the maintainers privately with reproduction details and affected version.
