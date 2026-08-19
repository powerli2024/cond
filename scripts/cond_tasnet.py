#!/usr/bin/env python3
"""与 VE T5 (`ve/scripts/cond_tasnet_model.py`) 同结构，best.pt 可直接 COND_TASNET_CKPT。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(channels)
        self.prelu = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.bn(self.conv(x)))


class SepBlock(nn.Module):
    def __init__(self, B: int, H: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.in_conv = nn.Conv1d(B, H, 1)
        self.depth_conv = nn.Conv1d(H, H, kernel_size, padding=padding, dilation=dilation, groups=H)
        self.bn = nn.BatchNorm1d(H)
        self.prelu = nn.PReLU()
        self.out_conv = nn.Conv1d(H, B, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.prelu(self.in_conv(x))
        y = self.prelu(self.bn(self.depth_conv(y)))
        y = self.out_conv(y)
        return self.prelu(y + residual)


class SpeakerConditionedConvTasNet(nn.Module):
    def __init__(
        self,
        *,
        n_src: int = 1,
        N: int = 256,
        L: int = 20,
        B: int = 128,
        H: int = 512,
        P: int = 3,
        X: int = 6,
        emb_dim: int = 192,
        block: str = "v3",
    ):
        super().__init__()
        self.n_src = n_src
        self.N, self.L = N, L
        self.block = block
        self.encoder = nn.Conv1d(1, N, kernel_size=L, stride=L // 2, padding=L // 2)
        self.film = nn.Linear(emb_dim, 2 * N)
        self.bottleneck = nn.Conv1d(N, B, 1)
        blocks: list[nn.Module] = []
        for _ in range(X):
            for r in range(P):
                if block == "v35":
                    blocks.append(SepBlock(B, H, kernel_size=3, dilation=2 ** r))
                else:
                    blocks.append(TemporalBlock(B, kernel_size=3, dilation=2 ** r))
        self.tcn = nn.Sequential(*blocks)
        self.mask_conv = nn.Conv1d(B, N * n_src, 1)
        self.prelu = nn.PReLU()
        self.decoder = nn.ConvTranspose1d(N, 1, kernel_size=L, stride=L // 2, padding=L // 2)

    def forward(self, mixture: torch.Tensor, spk_emb: torch.Tensor) -> torch.Tensor:
        if mixture.dim() == 3:
            mixture = mixture.squeeze(1)
        x = mixture.unsqueeze(1)
        w = self.prelu(self.encoder(x))
        gamma, beta = self.film(spk_emb).chunk(2, dim=-1)
        w = gamma.unsqueeze(-1) * w + beta.unsqueeze(-1)
        y = self.bottleneck(w)
        y = self.tcn(y)
        m = torch.sigmoid(self.mask_conv(y))
        m = m[:, : self.N, :]
        z = w * m
        out = self.decoder(z).squeeze(1)
        t = mixture.shape[-1]
        if out.shape[-1] > t:
            out = out[..., :t]
        elif out.shape[-1] < t:
            out = F.pad(out, (0, t - out.shape[-1]))
        return out


DEFAULT_ARCH = dict(
    n_src=1, N=256, L=20, B=128, H=512, P=3, X=6, emb_dim=192, block="v3",
)
