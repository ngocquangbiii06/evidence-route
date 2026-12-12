FROM ghcr.io/astral-sh/uv:0.12.23 AS uv

FROM python:3.12-slim AS builder

# git is only needed to fetch the commit-pinned dependencies in uv.lock.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /bin/

ENV UV_PYTHON_DOWNLOADS="never" \
    UV_LINK_MODE="copy" \
    UV_COMPILE_BYTECODE="1"

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --python 3.12 --frozen --no-dev --no-install-project

# Explicit allowlist of directories: tests, docs, and eval never enter the image.
COPY src/ ./src/
COPY configs/ ./configs/
COPY data/ ./data/
# The project install stays editable: the runtime resolves configs/ and data/ relative to /app/src.
RUN uv sync --python 3.12 --frozen --no-dev

FROM python:3.12-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin appuser

WORKDIR /app
COPY --from=builder --chown=appuser:appuser /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    HOME="/tmp" \
    EVIDENCE_ROUTE_MODE="offline" \
    EVIDENCE_ROUTE_HOST="0.0.0.0" \
    EVIDENCE_ROUTE_PORT="8080" \
    PYTHONDONTWRITEBYTECODE="1" \
    PYTHONUNBUFFERED="1"

USER appuser

EXPOSE 8080

CMD ["uvicorn", "evidence_route.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
