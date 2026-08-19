# Cond-TasNet

说话人条件 Conv-TasNet。在**已有** train / val / test 的 mix–s1 对上训练，**不合成 overlap / 混合数据**。

仓库：[https://github.com/powerli2024/cond](https://github.com/powerli2024/cond)

权重给 VE T5：`COND_TASNET_CKPT=.../checkpoints/best.pt`。竞赛提交默认仍是 mix ASR，换 Cond 前要过 +0.005 go rule。

## 数据

`DATA_ROOT`（AutoDL 默认 `/root/autodl-tmp`）：

```text
$DATA_ROOT/train/{mix,s1}/*.wav
$DATA_ROOT/val/{mix,s1}/*.wav
$DATA_ROOT/test/{mix,s1}/*.wav
```

同 stem 对齐。可选 `s2/`、`enroll/`（或 `kws/`）。也支持 `$DATA_ROOT/wav/{split}/...`。

- mix：混合语音  
- s1：目标说话人  
- enroll 缺失时用 **s1** 算 ECAPA（条件来自真实目标，不是再叠 mix）

16 kHz mono。

## 新环境（不要用 qwen3-asr）

```bash
git clone https://github.com/powerli2024/cond.git
cd cond
bash setup.sh          # conda env: cond
conda activate cond
DATA_ROOT=/root/autodl-tmp ./train.sh
```

`HF_ENDPOINT` 默认 `https://hf-mirror.com`（ECAPA：`speechbrain/spkrec-ecapa-voxceleb`）。

产出：`$OUTPUT_DIR/checkpoints/best.pt`（默认 `/root/autodl-tmp/cond_run`）。

## 相对旧 V3 的改动

| 旧问题 | 这里 |
| --- | --- |
| `synth_overlap_data.py` 叠 pos+noise | 删除；只扫真实三分集 |
| `random_split` 从 train 切 10% val | 用官方 `val/` |
| val 也 `augment_gain` | 仅 train |
| ckpt 常缺 `arch` | 写入 `arch` + `model` |
| `torch.cuda.amp.GradScaler` | `torch.amp.GradScaler("cuda")` |
| 无官方 test | `eval_test.py` 报 SI-SNR |

结构：与 VE T5 相同的 FiLM Cond-TasNet（默认 `block=v3`，encoder 上 FiLM，ECAPA 192-d），`best.pt` 含 `arch` + `model`。损失：SI-SNR + MR-STFT。`BLOCK=v35` 为 SepBlock 变体（VE 也能按 state_dict 识别）。

## 单条推理

```bash
python scripts/infer.py --ckpt best.pt --mix mix.wav --enroll enroll.wav --out est.wav
```
