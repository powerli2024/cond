#!/usr/bin/env python3
"""ECAPA 192-d：优先 enroll/kws，否则用 s1（真实目标，不是合成 mix）。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from audio import load_audio  # noqa: E402
from dataset import load_jsonl  # noqa: E402


def load_ecapa(ecapa_dir: Path, device: str):
    from speechbrain.inference.speaker import EncoderClassifier

    savedir = Path(ecapa_dir) if ecapa_dir else Path("pretrained/ecapa")
    savedir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(savedir),
        run_opts={"device": device},
    )
    try:
        return EncoderClassifier.from_hparams(**kwargs)
    except TypeError:
        kwargs.pop("run_opts", None)
        return EncoderClassifier.from_hparams(**kwargs)


@torch.no_grad()
def embed_file(clf, path: str, device: str) -> np.ndarray:
    wav = load_audio(path, 16000)
    if wav.size < 1600:
        wav = np.pad(wav, (0, 1600 - wav.size))
    t = torch.from_numpy(wav).unsqueeze(0).to(device)
    if device.startswith("cuda"):
        t = t.cuda()
    emb = clf.encode_batch(t)
    v = emb.squeeze().detach().cpu().numpy().astype(np.float32)
    n = float(np.linalg.norm(v) + 1e-8)
    return (v / n).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ecapa-dir", type=Path, default=Path(os.environ.get("ECAPA_DIR", "/root/autodl-tmp/ve_models/ecapa")))
    p.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
    args = p.parse_args()
    rows = load_jsonl(args.manifest)
    clf = load_ecapa(args.ecapa_dir, args.device)
    embs: dict[str, np.ndarray] = {}
    n_enroll = 0
    for r in tqdm(rows, desc=args.manifest.stem):
        src = r.get("enroll_path") or r["target_path"]
        if r.get("enroll_path"):
            n_enroll += 1
        embs[r["uid"]] = embed_file(clf, src, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{k: v for k, v in embs.items()})
    meta = args.out.with_suffix(".json")
    meta.write_text(
        json.dumps({"n": len(embs), "n_enroll": n_enroll, "n_from_s1": len(embs) - n_enroll}, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] {args.out} n={len(embs)} enroll={n_enroll} from_s1={len(embs)-n_enroll}")
    if n_enroll == 0:
        print("[NOTE] 无独立 enroll：训练条件来自 s1。评测时请用同一说话人参考，勿用 mix。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
