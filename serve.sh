#!/bin/bash
# Run natively, without Docker (fastest on Apple Silicon: MLX uses the Metal GPU).
# Needs uv (https://docs.astral.sh/uv/). Same settings as the Docker image:
#   MODEL=... PORT=8000 VIZ_PORT=8765 MAX_TOKENS=8192 ./serve.sh [extra mlx_lm.server args]
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${MODEL:-mlx-community/gemma-4-e4b-it-4bit}"
extra=()
[ "$(uname -s)" = "Linux" ] && extra=(--with "mlx[${MLX_BACKEND:-cpu}]==0.32.5")
exec uv run --no-project --python 3.12 --with-requirements requirements.txt "${extra[@]+"${extra[@]}"}" \
  python viz/serve_viz.py --model "$MODEL" --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --max-tokens "${MAX_TOKENS:-8192}" "$@"
