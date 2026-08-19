#!/usr/bin/env python3
"""16 kHz mono load / pad."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_audio(path: str | Path, sr: int = 16000) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(str(path), sr=sr, mono=True)
    return wav.astype(np.float32)


def pad_or_trim(wav: np.ndarray, n: int) -> np.ndarray:
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    if w.size >= n:
        return w[:n]
    out = np.zeros(n, dtype=np.float32)
    out[: w.size] = w
    return out


def peak_normalize(wav: np.ndarray, peak: float = 0.99) -> np.ndarray:
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    m = float(np.max(np.abs(y)) + 1e-8)
    return (y * min(1.0, peak / m)).astype(np.float32)
