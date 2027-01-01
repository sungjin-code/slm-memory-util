# bullseye (glibc 2.31) on purpose: newer glibc starts threads with clone3, which the seccomp profile of
# Docker < 20.10.10 rejects ("pthread_create failed: Operation not permitted", CUDA error 304).
FROM python:3.12-slim-bullseye
COPY --from=ghcr.io/astral-sh/uv:0.11.23 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-cache
COPY *.py entrypoint.sh note_labels.csv ./
RUN chmod -R a+rX /app/*.py /app/note_labels.csv && chmod a+rx entrypoint.sh
ARG GIT_COMMIT=unknown
# Every path that is written to lives under /data (the only writable mount) or the /tmp tmpfs.
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GIT_COMMIT=$GIT_COMMIT \
    DATA_DIR=/data MODEL_DIR=/data/models RESULT_DIR=/data/results \
    HOME=/tmp USER=knowact HF_HOME=/data/hf_cache XDG_CACHE_HOME=/data/hf_cache TORCH_HOME=/data/hf_cache/torch \
    CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
ENTRYPOINT ["/app/entrypoint.sh"]
