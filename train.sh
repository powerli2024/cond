#!/usr/bin/env bash
# 扫描真实 train/val/test → 缓存 ECAPA → 训练 → test SI-SNR。
# 不合成 overlap。DATA_ROOT 下应有 train/{mix,s1}/、val/、test/。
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
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export DEVICE="${DEVICE:-cuda:0}"
export ECAPA_DIR="${ECAPA_DIR:-/root/autodl-tmp/ve_models/ecapa}"

MAN="$OUTPUT_DIR/manifests"
EMB="$OUTPUT_DIR/embeddings"
CKPT="$OUTPUT_DIR/checkpoints"
mkdir -p "$MAN" "$EMB" "$CKPT"

echo "[1/4] scan $DATA_ROOT/{train,val,test}"
python scripts/scan_splits.py --data-root "$DATA_ROOT" --out-dir "$MAN"

need() {
  [[ -f "$1" ]] || { echo "缺少 $1"; exit 1; }
}
need "$MAN/train.jsonl"
need "$MAN/val.jsonl"

echo "[2/4] ECAPA embeddings"
for split in train val test; do
  if [[ -f "$MAN/${split}.jsonl" ]]; then
    python scripts/cache_embeddings.py \
      --manifest "$MAN/${split}.jsonl" \
      --out "$EMB/${split}.npz" \
      --ecapa-dir "$ECAPA_DIR" \
      --device "$DEVICE"
  fi
done

echo "[3/4] train (official val, no random_split)"
python scripts/train.py \
  --train-manifest "$MAN/train.jsonl" \
  --val-manifest "$MAN/val.jsonl" \
  --train-emb "$EMB/train.npz" \
  --val-emb "$EMB/val.npz" \
  --out-dir "$OUTPUT_DIR" \
  --device "$DEVICE" \
  --epochs "${EPOCHS:-80}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --lr "${LR:-1e-3}" \
  --segment-sec "${SEGMENT_SEC:-4}" \
  --patience "${PATIENCE:-12}" \
  --block "${BLOCK:-v3}"

echo "[4/4] test SI-SNR"
if [[ -f "$MAN/test.jsonl" && -f "$EMB/test.npz" ]]; then
  python scripts/eval_test.py \
    --ckpt "$CKPT/best.pt" \
    --test-manifest "$MAN/test.jsonl" \
    --test-emb "$EMB/test.npz" \
    --out "$OUTPUT_DIR/test_metrics.json" \
    --device "$DEVICE"
else
  echo "[WARN] 无 test manifest，跳过 eval"
fi

echo
echo "best.pt → $CKPT/best.pt"
echo "VE T5: COND_TASNET_CKPT=$CKPT/best.pt"
