# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
ARG INSTALL_NUMBA=true
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_NUMBA" = "true" ]; then \
      uv sync --locked --no-dev --no-editable --extra numba; \
    else uv sync --locked --no-dev --no-editable; fi

FROM python:3.12-slim AS runtime
LABEL org.opencontainers.image.source="https://github.com/dessumt/Project2026fast-operations-on-embeddings"
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
    NUMBA_CACHE_DIR=/tmp/numba-cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2
RUN useradd --create-home --uid 10001 app && mkdir /data && chown app:app /data
COPY --from=builder /opt/venv /opt/venv
USER app
WORKDIR /data
ENTRYPOINT ["embedops"]
CMD ["demo"]
