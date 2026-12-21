"""
Enhanced Deep Super-Resolution Network (EDSR) baseline for Sentinel-2 imagery.
Supports reproducible 2x upsampling (10 m -> 5 m SEN2VENuS benchmark) and is
extensible to higher scale factors once suitable registered sub-4 m reference
datasets are available and validated.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, n_feats: int, kernel_size: int = 3, res_scale: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=pad, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=pad, bias=True),
        )
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class Upsampler(nn.Sequential):
    def __init__(self, scale: int, n_feats: int) -> None:
        layers: list[nn.Module] = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log2(scale))):
                layers.append(nn.Conv2d(n_feats, 4 * n_feats, kernel_size=3, padding=1))
                layers.append(nn.PixelShuffle(2))
        elif scale == 3:
            layers.append(nn.Conv2d(n_feats, 9 * n_feats, kernel_size=3, padding=1))
            layers.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f"Unsupported upsampling scale: {scale}. Supported: 2, 3, 4.")
        super().__init__(*layers)


class EDSR(nn.Module):
    """EDSR baseline architecture operating on normalized multispectral reflectance tensors."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int | None = None,
        n_resblocks: int = 16,
        n_feats: int = 64,
        scale: int = 2,
        res_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.scale = scale
        self.n_resblocks = n_resblocks
        self.n_feats = n_feats

        self.head = nn.Conv2d(in_channels, n_feats, kernel_size=3, padding=1)
        self.body = nn.Sequential(
            *[ResBlock(n_feats, res_scale=res_scale) for _ in range(n_resblocks)],
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1),
        )
        self.tail = nn.Sequential(
            Upsampler(scale, n_feats),
            nn.Conv2d(n_feats, self.out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_head = self.head(x)
        res = self.body(x_head) + x_head
        out = self.tail(res)
        return out

    def get_architecture_meta(self) -> dict:
        return {
            "architecture": "EDSR-baseline",
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "n_resblocks": self.n_resblocks,
            "n_feats": self.n_feats,
            "scale": self.scale,
        }
