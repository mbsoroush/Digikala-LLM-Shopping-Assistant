FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_CONCURRENT_DOWNLOADS=4 \
    UV_HTTP_TIMEOUT=120 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY prompts ./prompts
COPY app ./app
RUN uv sync --locked --no-dev

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /models /app/.cache \
    && chown -R app:app /models /app/.cache
USER app

EXPOSE 8501
CMD ["streamlit", "run", "app/demo.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
