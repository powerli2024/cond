#!/usr/bin/env python3
"""真实 mix/s1 对。仅 train 做 gain 增强。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from audio import load_audio, pad_or_trim


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class MixTargetDataset(Dataset):
    def __init__(
        self,
        manifest: Path,
        sr: int = 16000,
        segment_sec: float = 4.0,
        augment_gain: bool = False,
        embeddings: dict[str, np.ndarray] | None = None,
    ):
        self.rows = load_jsonl(Path(manifest))
        self.sr = sr
        self.seg = int(segment_sec * sr)
        self.augment_gain = augment_gain
        self.embeddings = embeddings or {}
        if not self.rows:
            raise SystemExit(f"empty manifest {manifest}")

    def __len__(self) -> int:
        return len(self.rows)

    def _crop(self, mix: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = min(len(mix), len(tgt))
        mix, tgt = mix[:n], tgt[:n]
        if n <= self.seg:
            return pad_or_trim(mix, self.seg), pad_or_trim(tgt, self.seg)
        if self.augment_gain:
            start = int(np.random.randint(0, n - self.seg + 1))
        else:
            start = 0
        return mix[start : start + self.seg], tgt[start : start + self.seg]

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        mix = load_audio(r["mix_path"], self.sr)
        tgt = load_audio(r["target_path"], self.sr)
        mix, tgt = self._crop(mix, tgt)
        if self.augment_gain:
            g = float(np.random.uniform(0.7, 1.15))
            mix = mix * g
            tgt = tgt * g
        uid = r["uid"]
        emb = self.embeddings.get(uid)
        if emb is None:
            raise KeyError(f"missing embedding for {uid}")
        return {
            "mix": torch.from_numpy(mix.copy()),
            "target": torch.from_numpy(tgt.copy()),
            "cond": torch.from_numpy(np.asarray(emb, dtype=np.float32)),
            "uid": uid,
        }


def collate(batch: list[dict]) -> dict:
    return {
        "mix": torch.stack([b["mix"] for b in batch]),
        "target": torch.stack([b["target"] for b in batch]),
        "cond": torch.stack([b["cond"] for b in batch]),
        "uid": [b["uid"] for b in batch],
    }
