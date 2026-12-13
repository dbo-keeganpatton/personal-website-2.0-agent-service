# syntax=docker/dockerfile:1

# ---- build: resolve the locked dependencies into a virtualenv, and bake in the embedding model ----
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
# The optional RETRIEVER=hybrid mode needs this model. Baking it in means the container never downloads anything at runtime.
# Not fatal: the default RETRIEVER=bm25 needs no model, so a failure here (e.g. a missing system library) must not block a deploy.
RUN mkdir -p .cache/fastembed && \
    (.venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='.cache/fastembed')" \
    || echo "WARNING: embedding model not baked in; RETRIEVER=hybrid will not work in this image")

# ---- run: no uv, no compilers, not root ----
FROM python:3.13-slim-bookworm AS runtime
RUN useradd --system --uid 10001 --no-create-home app
WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY --from=builder /app/.cache ./.cache
COPY knowledge ./knowledge
# DATA_DIR holds sessions/checkpoints (ephemeral on Heroku: reset on restart). The budget ledger uses Postgres via DATABASE_URL (see docs/deploy.md).
# RETRIEVER=bm25 idles around 140 MB; hybrid idles around 400 MB (measured), too tight for a 512 MB dyno.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/tmp/site-agent RETRIEVER=bm25 HF_HUB_OFFLINE=1
USER 10001
# One worker on purpose: rate limits, the circuit breaker and session locks live in process memory.
CMD ["sh", "-c", "exec uvicorn --factory site_agent.server:create_app_from_env --host 0.0.0.0 --port ${PORT:-8000}"]
