#!/usr/bin/env python3
"""SI-SNR + 多分辨率 STFT。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def si_snr(est: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """[B,T] → [B]，越大越好。"""
    est = est - est.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    dot = torch.sum(est * target, dim=-1, keepdim=True)
    s_target = dot * target / (torch.sum(target ** 2, dim=-1, keepdim=True) + eps)
    e_noise = est - s_target
    return 10 * torch.log10(
        (torch.sum(s_target ** 2, dim=-1) + eps) / (torch.sum(e_noise ** 2, dim=-1) + eps)
    )


def si_snr_loss(est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -si_snr(est, target).mean()


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(512, 1024, 2048), hop_ratio=0.25):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_ratio = hop_ratio

    def forward(self, est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for n_fft in self.fft_sizes:
            hop = int(n_fft * self.hop_ratio)
            win = torch.hann_window(n_fft, device=est.device, dtype=est.dtype)
            mag_e = torch.abs(torch.stft(est, n_fft=n_fft, hop_length=hop, window=win, return_complex=True))
            mag_t = torch.abs(torch.stft(target, n_fft=n_fft, hop_length=hop, window=win, return_complex=True))
            loss = loss + F.l1_loss(mag_e, mag_t)
        return loss / len(self.fft_sizes)


class SeparationLoss(nn.Module):
    def __init__(self, stft_weight: float = 0.5):
        super().__init__()
        self.stft_weight = stft_weight
        self.mr_stft = MultiResolutionSTFTLoss()

    def forward(self, est: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        l_si = si_snr_loss(est, target)
        l_stft = self.mr_stft(est, target)
        total = l_si + self.stft_weight * l_stft
        return total, {"si_snr": -float(l_si.detach()), "stft": float(l_stft.detach())}
