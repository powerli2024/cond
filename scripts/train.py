#!/usr/bin/env python3
"""在官方 train/val 上训练 Cond-TasNet。不用合成 overlap，不从 train 再切 val。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
from losses import SeparationLoss, si_snr  # noqa: E402


def load_embs(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def run_epoch(model, loader, loss_fn, opt, scaler, device, train: bool) -> dict:
    model.train(train)
    tot, n = 0.0, 0
    sisnr_sum = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, leave=False, desc="train" if train else "val"):
            mix = batch["mix"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            cond = batch["cond"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                est = model(mix, cond)
                loss, stats = loss_fn(est, tgt)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
            bs = mix.size(0)
            tot += float(loss.detach()) * bs
            sisnr_sum += float(si_snr(est.float(), tgt.float()).mean().detach()) * bs
            n += bs
    return {"loss": tot / max(n, 1), "si_snr": sisnr_sum / max(n, 1)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, required=True)
    p.add_argument("--train-emb", type=Path, required=True)
    p.add_argument("--val-emb", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--segment-sec", type=float, default=4.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--stft-weight", type=float, default=0.5)
    p.add_argument("--block", choices=("v3", "v35"), default="v3", help="须与 VE T5 加载器一致；默认 v3")
    p.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = args.out_dir
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = MixTargetDataset(
        args.train_manifest,
        segment_sec=args.segment_sec,
        augment_gain=True,
        embeddings=load_embs(args.train_emb),
    )
    val_ds = MixTargetDataset(
        args.val_manifest,
        segment_sec=args.segment_sec,
        augment_gain=False,
        embeddings=load_embs(args.val_emb),
    )
    train_ld = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
        drop_last=True,
    )
    val_ld = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, args.num_workers // 2),
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )

    arch = dict(DEFAULT_ARCH)
    arch["block"] = args.block
    model = SpeakerConditionedConvTasNet(**arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = SeparationLoss(stft_weight=args.stft_weight)

    best, bad = -1e9, 0
    hist = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_ld, loss_fn, opt, scaler, device, True)
        va = run_epoch(model, val_ld, loss_fn, opt, scaler, device, False)
        sched.step(va["si_snr"])
        rec = {"epoch": epoch, "train": tr, "val": va, "lr": opt.param_groups[0]["lr"]}
        hist.append(rec)
        print(
            f"epoch {epoch:03d}  train_sisnr={tr['si_snr']:.3f}  "
            f"val_sisnr={va['si_snr']:.3f}  val_loss={va['loss']:.4f}  lr={rec['lr']:.2e}"
        )
        payload = {
            "epoch": epoch,
            "arch": arch,
            "val_si_snr": va["si_snr"],
            "model": model.state_dict(),
        }
        torch.save(payload, ckpt_dir / "last.pt")
        if va["si_snr"] > best:
            best = va["si_snr"]
            bad = 0
            torch.save(payload, ckpt_dir / "best.pt")
            print(f"  -> saved best.pt  val_si_snr={best:.3f}")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch} (patience={args.patience})")
                break

    (out / "train_history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"[DONE] best val SI-SNR={best:.3f}  elapsed={time.time()-t0:.0f}s  {ckpt_dir/'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
