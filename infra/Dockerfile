FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY src ./src
RUN pip install --upgrade pip && \
    pip install fastapi pydantic httpx uvicorn

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MEETSCRIBE_HOST=0.0.0.0 \
    MEETSCRIBE_PORT=8000

RUN groupadd --system meetscribe && useradd --system --gid meetscribe --create-home meetscribe

WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY src ./src

USER meetscribe
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "meetscribe.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
