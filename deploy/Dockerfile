FROM ghcr.io/astral-sh/uv:0.9.17 AS uv

FROM python:3.12-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project \
    | grep -v -E '^(nvidia-|cuda-|triton)' > requirements.txt \
    && uv venv /opt/venv \
    && VIRTUAL_ENV=/opt/venv uv pip install --no-deps --torch-backend cpu \
    -r requirements.txt

FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data /hf \
    && chown -R app:app /data /hf
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY src ./src
COPY prompts ./prompts
COPY tools ./tools
COPY data/norms ./data/norms
COPY deploy/serve_api.py ./serve_api.py
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf \
    STORAGE__DB_PATH=/data/app.db
USER app
EXPOSE 8000
CMD ["python", "serve_api.py"]
