#!/usr/bin/env bash
# 新建独立 conda 环境 cond（不要混进 qwen3-asr）。
set -euo pipefail
ENV_NAME="${ENV_NAME:-cond}"
PYTHON_VER="${PYTHON_VER:-3.11}"

if ! command -v conda >/dev/null 2>&1; then
  echo "需要 conda。AutoDL 一般 source /root/miniconda3/etc/profile.d/conda.sh"
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "[OK] env $ENV_NAME 已存在"
else
  echo "[..] conda create -n $ENV_NAME python=$PYTHON_VER"
  conda create -n "$ENV_NAME" python="$PYTHON_VER" -y
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

python -m pip install -U pip
if ! python -c "import torch" 2>/dev/null; then
  echo "[..] 安装 torch（CUDA 由当前机器 pip/conda 决定）"
  python -m pip install "torch>=2.4" "torchaudio>=2.4"
fi
python -m pip install -r "$(dirname "$0")/requirements.txt"

echo
echo "激活: conda activate $ENV_NAME"
echo "然后: DATA_ROOT=/root/autodl-tmp ./train.sh"
