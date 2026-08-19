#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${ENV_NAME:-cond}"
fi
export DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
export OUTPUT_DIR="${OUTPUT_DIR:-/root/autodl-tmp/cond_run}"
export DEVICE="${DEVICE:-cuda:0}"

python scripts/eval_test.py \
  --ckpt "${1:-$OUTPUT_DIR/checkpoints/best.pt}" \
  --test-manifest "$OUTPUT_DIR/manifests/test.jsonl" \
  --test-emb "$OUTPUT_DIR/embeddings/test.npz" \
  --out "$OUTPUT_DIR/test_metrics.json" \
  --device "$DEVICE"
