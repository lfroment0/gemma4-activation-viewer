# Gemma 4 activation viewer: mlx-lm OpenAI server (:8000) + live activation viewer (:8765).
#
# CPU (default, runs anywhere incl. Docker Desktop on a Mac):
#   docker build -t gemma4-activation-viewer .
# NVIDIA GPU (MLX CUDA backend, needs the NVIDIA Container Toolkit):
#   docker build -t gemma4-activation-viewer:cuda \
#     --build-arg BASE=nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04 --build-arg MLX_BACKEND=cuda12 .
ARG BASE=debian:bookworm-slim
FROM ${BASE}

ARG MLX_BACKEND=cpu
ARG MLX_VERSION=0.32.5

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

COPY requirements.txt /app/requirements.txt
RUN uv venv --python 3.12 /opt/venv \
 && uv pip install --no-cache -r /app/requirements.txt "mlx[${MLX_BACKEND}]==${MLX_VERSION}"

COPY viz /app/viz
COPY docker/entrypoint.sh /app/entrypoint.sh

# Everything downloaded or generated lives in /data (a volume): HF cache and converted models.
RUN useradd --create-home app \
 && mkdir -p /data && chown app:app /data \
 && chmod +x /app/entrypoint.sh
USER app
WORKDIR /app

ENV HF_HOME=/data/hf \
    MODEL=mlx-community/gemma-4-e4b-it-4bit \
    PORT=8000 \
    VIZ_PORT=8765 \
    VIZ_HOST=0.0.0.0 \
    MAX_TOKENS=8192

EXPOSE 8000 8765
VOLUME ["/data"]
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["serve"]
