#!/usr/bin/env python3
"""单条 mix + 参考 wav → 估计目标。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from audio import load_audio, peak_normalize  # noqa: E402
from cache_embeddings import embed_file, load_ecapa  # noqa: E402
from cond_tasnet import DEFAULT_ARCH, SpeakerConditionedConvTasNet  # noqa: E402


@torch.no_grad()
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--mix", type=Path, required=True)
    p.add_argument("--enroll", type=Path, required=True, help="目标说话人参考（enroll 或 s1 片段）")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ecapa-dir", type=Path, default=Path(os.environ.get("ECAPA_DIR", "/root/autodl-tmp/ve_models/ecapa")))
    p.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    arch = dict(DEFAULT_ARCH)
    saved = ckpt.get("arch") or {}
    arch.update({k: v for k, v in saved.items() if k in DEFAULT_ARCH})
    model = SpeakerConditionedConvTasNet(**arch).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    mix = load_audio(args.mix, 16000)
    clf = load_ecapa(args.ecapa_dir, str(device))
    cond = embed_file(clf, str(args.enroll), str(device))
    mix_t = torch.from_numpy(mix).unsqueeze(0).to(device)
    cond_t = torch.from_numpy(cond).unsqueeze(0).to(device)
    est = model(mix_t, cond_t).squeeze(0).cpu().numpy()
    est = peak_normalize(est)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), est, 16000)
    print(f"[OK] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
