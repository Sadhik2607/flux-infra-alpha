# syntax=docker/dockerfile:1
FROM python:3.12-slim-trixie AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src HF_HOME=/cache
WORKDIR /app
RUN apt-get update && apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app && useradd --uid 10001 --gid 10001 --no-create-home app \
    && mkdir /cache && chown 10001:10001 /cache
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
EXPOSE 8000
STOPSIGNAL SIGTERM
CMD ["python", "-m", "uvicorn", "flux_lab.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

FROM base AS cpu
ENV FLUX_BACKEND=stub
USER 10001:10001

FROM base AS gpu
# The host supplies NVIDIA kernel drivers. The pinned PyTorch wheel supplies CUDA userspace.
# A C compiler is needed by the optional torch.compile/Triton experiment.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-gpu.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128 \
    && python -m pip install --no-cache-dir -r requirements-gpu.txt
ENV FLUX_BACKEND=cuda
USER 10001:10001
