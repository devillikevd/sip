"""Histogram-Key Exposure Calibrator (HK-EC): lightweight global exposure head.

Designed as a plug-in global calibrator (~20K params) conditioned on low-res
BT.601 luminance histograms, RGB channel moments, and quantile statistics from
both the raw low-light input and the restored backbone output. Zero-initialized
final layer ensures exact identity mapping at epoch 0.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def extract_exposure_key(
    rgb: torch.Tensor,
    num_bins: int = 32,
) -> torch.Tensor:
    """Extract global exposure descriptors (B, num_bins + 11) from RGB in [0, 1]."""
    x = rgb.float().clamp(0.0, 1.0)
    b = x.shape[0]
    y = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]  # (B, H, W)
    y_flat = y.reshape(b, -1)

    feats = []
    for i in range(b):
        yi = y_flat[i]
        hist = torch.histc(yi, bins=num_bins, min=0.0, max=1.0)
        hist = hist / (hist.sum() + 1e-6)
        rgb_i = x[i].reshape(3, -1)
        ch_mean = rgb_i.mean(dim=1)
        ch_std = rgb_i.std(dim=1)
        qs = torch.quantile(
            yi[::max(1, yi.numel() // 16384)],
            torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=x.device),
        )
        feats.append(torch.cat([hist, ch_mean, ch_std, qs], dim=0))
    return torch.stack(feats, dim=0)


class HistKeyExposureCalibrator(nn.Module):
    """Predicts bounded per-image (g_R, g_G, g_B, gamma, bias) from global keys."""

    def __init__(
        self,
        num_bins: int = 32,
        hidden: int = 128,
        dropout: float = 0.20,
        gain_range: float = 0.28,
        gamma_range: float = 0.28,
        bias_range: float = 0.08,
    ):
        super().__init__()
        in_dim = 2 * (num_bins + 11)
        self.num_bins = num_bins
        self.gain_range = gain_range
        self.gamma_range = gamma_range
        self.bias_range = bias_range

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 5),
        )
        # Zero-init final layer -> exact identity (gains=1, gamma=1, bias=0)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def predict_params(self, in_key: torch.Tensor, pred_key: torch.Tensor):
        raw = self.mlp(torch.cat([in_key, pred_key], dim=-1))
        g_rgb = 1.0 + self.gain_range * torch.tanh(raw[:, 0:3])
        gamma = 1.0 + self.gamma_range * torch.tanh(raw[:, 3:4])
        bias = self.bias_range * torch.tanh(raw[:, 4:5])
        return g_rgb, gamma, bias

    def apply_tone(
        self,
        pred_rgb: torch.Tensor,
        g_rgb: torch.Tensor,
        gamma: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        p = pred_rgb.clamp(1e-5, 1.0)
        g = g_rgb[:, :, None, None]
        gm = gamma[:, :, None, None]
        bi = bias[:, :, None, None]
        return (g * torch.pow(p, gm) + bi).clamp(0.0, 1.0)

    def forward(self, in_rgb: torch.Tensor, pred_rgb: torch.Tensor) -> torch.Tensor:
        in_key = extract_exposure_key(in_rgb, self.num_bins)
        pred_key = extract_exposure_key(pred_rgb, self.num_bins)
        g_rgb, gamma, bias = self.predict_params(in_key, pred_key)
        return self.apply_tone(pred_rgb, g_rgb, gamma, bias)

