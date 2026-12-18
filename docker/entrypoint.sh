#!/bin/bash
# Commands:
#   serve [extra mlx_lm.server args]   OpenAI API on :$PORT + activation viewer on :$VIZ_PORT (default)
#   convert HF_REPO NAME               quantize a Hugging Face model to 4-bit MLX in /data/models/NAME
#                                      (serve it with MODEL=/data/models/NAME)
#   anything else                      run as a command, e.g. `bash` or `python ...`
set -euo pipefail
cmd="${1:-serve}"; [ $# -gt 0 ] && shift

case "$cmd" in
  serve)
    exec python /app/viz/serve_viz.py --model "$MODEL" --host 0.0.0.0 --port "$PORT" \
      --max-tokens "$MAX_TOKENS" "$@"
    ;;
  convert)
    [ $# -ge 2 ] || { echo "usage: convert HF_REPO NAME [mlx_lm.convert args]" >&2; exit 2; }
    repo="$1"; name="$2"; shift 2
    mkdir -p /data/models
    exec mlx_lm.convert --hf-path "$repo" --mlx-path "/data/models/$name" \
      -q --q-bits 4 --q-group-size 64 --q-mode affine "$@"
    ;;
  *)
    exec "$cmd" "$@"
    ;;
esac
