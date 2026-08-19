#!/usr/bin/env python3
"""官方 test 上算 SI-SNR（不合成）。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from cond_tasnet import DEFAULT_ARCH, SpeakerConditionedConvTasNet  # noqa: E402
from dataset import MixTargetDataset, collate  # noqa: E402
from losses import si_snr  # noqa: E402


def load_embs(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


@torch.no_grad()
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--test-manifest", type=Path, required=True)
    p.add_argument("--test-emb", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/test_metrics.json"))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--segment-sec", type=float, default=4.0)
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

    ds = MixTargetDataset(
        args.test_manifest,
        segment_sec=args.segment_sec,
        augment_gain=False,
        embeddings=load_embs(args.test_emb),
    )
    ld = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    scores = []
    for batch in tqdm(ld, desc="test"):
        mix = batch["mix"].to(device)
        tgt = batch["target"].to(device)
        cond = batch["cond"].to(device)
        est = model(mix, cond)
        s = si_snr(est.float(), tgt.float()).detach().cpu().numpy()
        scores.extend(s.tolist())
    arr = np.asarray(scores, dtype=np.float64)
    report = {
        "n": int(arr.size),
        "si_snr_mean": float(arr.mean()) if arr.size else None,
        "si_snr_median": float(np.median(arr)) if arr.size else None,
        "ckpt": str(args.ckpt),
        "epoch": ckpt.get("epoch"),
        "val_si_snr_at_save": ckpt.get("val_si_snr"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
