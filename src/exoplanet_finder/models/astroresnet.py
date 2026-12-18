"""Modernized Residual Multi-View 1D CNN (AstroResNet1D) for Exoplanet Transit Vetting.

Improvements over 2018 AstroNet:
1. Residual Conv1d blocks with BatchNorm1d + GELU + Squeeze-and-Excitation channel attention.
2. Dual Adaptive Avg+Max Pooling replaces the 9M-param Flatten->Dense bottleneck (~0.6M params total).
3. Multi-channel Local Tower ([local, odd, even]) directly exposes odd-vs-even transit depth
   discrepancies of eclipsing binaries.
4. Dedicated Secondary Eclipse Tower scans phase +0.5 for stellar occultations.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SqueezeExcite1D(nn.Module):
    """Lightweight 1D Squeeze-and-Excitation channel reweighting block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x).unsqueeze(-1)
        return x * scale


class ResBlock1D(nn.Module):
    """1D Residual Convolutional Block with BatchNorm, GELU, SE, and MaxPool downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        pool_stride: int = 2,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SqueezeExcite1D(out_channels)
        self.skip = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.pool = nn.MaxPool1d(kernel_size=3, stride=pool_stride, padding=1) if pool_stride > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + residual)
        return self.pool(out)


class _ResidualTower(nn.Module):
    def __init__(self, in_channels: int, channels: list[int], kernel_size: int = 5) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        c_in = in_channels
        for idx, c_out in enumerate(channels):
            # Avoid pooling on the final block so Grad-CAM keeps crisp temporal resolution
            stride = 2 if idx < len(channels) - 1 else 1
            blocks.append(ResBlock1D(c_in, c_out, kernel_size=kernel_size, pool_stride=stride))
            c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.last_conv: nn.Conv1d = blocks[-1].conv2  # type: ignore[assignment]
        self.out_dim = channels[-1] * 2  # concat(AvgPool, MaxPool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.blocks(x)
        avg_p = feat.mean(dim=-1)
        max_p = feat.amax(dim=-1)
        return torch.cat([avg_p, max_p], dim=1)


class AstroResNet1D(nn.Module):
    """Compact Multi-View Residual 1D CNN for separating planets from eclipsing binaries."""

    def __init__(
        self,
        use_multiview: bool = True,
        global_channels: list[int] | None = None,
        local_channels: list[int] | None = None,
        secondary_channels: list[int] | None = None,
        kernel_size: int = 5,
        head_dims: list[int] | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.use_multiview = use_multiview
        g_ch = global_channels or [16, 32, 64, 128, 128]
        l_ch = local_channels or [16, 32, 64]
        s_ch = secondary_channels or [16, 32]
        h_dims = head_dims or [256, 128]

        self.global_tower = _ResidualTower(in_channels=1, channels=g_ch, kernel_size=kernel_size)
        local_in_ch = 3 if use_multiview else 1
        self.local_tower = _ResidualTower(in_channels=local_in_ch, channels=l_ch, kernel_size=kernel_size)

        self.global_last_conv = self.global_tower.last_conv
        self.local_last_conv = self.local_tower.last_conv

        total_dim = self.global_tower.out_dim + self.local_tower.out_dim
        if use_multiview:
            self.secondary_tower: _ResidualTower | None = _ResidualTower(
                in_channels=1, channels=s_ch, kernel_size=kernel_size
            )
            total_dim += self.secondary_tower.out_dim
        else:
            self.secondary_tower = None

        layers: list[nn.Module] = [nn.LayerNorm(total_dim)]
        in_dim = total_dim
        for i, h_dim in enumerate(h_dims):
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout if i == 0 else dropout * 0.67))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.head = nn.Sequential(*layers)

    def forward(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
        secondary_view: torch.Tensor | None = None,
    ) -> torch.Tensor:
        g = self.global_tower(global_view)
        if not self.use_multiview and local_view.shape[1] > 1:
            local_view = local_view[:, :1, :]
        loc = self.local_tower(local_view)
        parts = [g, loc]
        if self.use_multiview and self.secondary_tower is not None:
            if secondary_view is None:
                secondary_view = torch.zeros_like(local_view[:, :1, :])
            parts.append(self.secondary_tower(secondary_view))
        fused = torch.cat(parts, dim=1)
        return self.head(fused).squeeze(-1)
