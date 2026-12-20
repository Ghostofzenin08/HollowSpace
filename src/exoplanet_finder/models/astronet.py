"""Faithful PyTorch reproduction of Google Brain's AstroNet (Shallue & Vanderburg, 2018).

Matches the verified `local_global` configuration in google-research/exoplanet-ml:
- Global tower: 5 blocks x 2 Conv1d (16->32->64->128->256, k=5, same), MaxPool1d(5, stride=2)
- Local tower:  2 blocks x 2 Conv1d (16->32, k=5, same), MaxPool1d(7, stride=2)
- Fusion head:  4 x Linear(512, ReLU) -> Linear(1)
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_conv_tower(
    in_channels: int,
    num_blocks: int,
    block_size: int,
    initial_filters: int,
    kernel_size: int,
    pool_size: int,
    pool_stride: int,
    use_batchnorm: bool = False,
) -> tuple[nn.Sequential, nn.Conv1d]:
    layers: list[nn.Module] = []
    c_in = in_channels
    last_conv: nn.Conv1d | None = None
    pad = kernel_size // 2
    pool_pad = pool_size // 2

    for b in range(num_blocks):
        c_out = initial_filters * (2**b)
        for _ in range(block_size):
            conv = nn.Conv1d(c_in, c_out, kernel_size=kernel_size, padding=pad, bias=not use_batchnorm)
            layers.append(conv)
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(c_out))
            layers.append(nn.ReLU(inplace=False))
            c_in = c_out
            last_conv = conv
        layers.append(nn.MaxPool1d(kernel_size=pool_size, stride=pool_stride, padding=pool_pad))

    assert last_conv is not None
    return nn.Sequential(*layers), last_conv


class AstroNet1D(nn.Module):
    """Dual-branch Global + Local 1D CNN reproducing Shallue & Vanderburg (2018)."""

    def __init__(
        self,
        global_bins: int = 2001,
        local_bins: int = 201,
        global_num_blocks: int = 5,
        global_block_size: int = 2,
        global_initial_filters: int = 16,
        global_kernel_size: int = 5,
        global_pool_size: int = 5,
        global_pool_stride: int = 2,
        local_num_blocks: int = 2,
        local_block_size: int = 2,
        local_initial_filters: int = 16,
        local_kernel_size: int = 5,
        local_pool_size: int = 7,
        local_pool_stride: int = 2,
        dense_layers: int = 4,
        dense_units: int = 512,
        dropout: float = 0.0,
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()
        self.use_multiview = False
        self.global_tower, self.global_last_conv = _make_conv_tower(
            in_channels=1,
            num_blocks=global_num_blocks,
            block_size=global_block_size,
            initial_filters=global_initial_filters,
            kernel_size=global_kernel_size,
            pool_size=global_pool_size,
            pool_stride=global_pool_stride,
            use_batchnorm=use_batchnorm,
        )
        self.local_tower, self.local_last_conv = _make_conv_tower(
            in_channels=1,
            num_blocks=local_num_blocks,
            block_size=local_block_size,
            initial_filters=local_initial_filters,
            kernel_size=local_kernel_size,
            pool_size=local_pool_size,
            pool_stride=local_pool_stride,
            use_batchnorm=use_batchnorm,
        )

        # Dynamically compute flattened concat size for exact compatibility with any bin count
        with torch.no_grad():
            g_out = self.global_tower(torch.zeros(1, 1, global_bins)).flatten(1)
            l_out = self.local_tower(torch.zeros(1, 1, local_bins)).flatten(1)
            concat_dim = g_out.shape[1] + l_out.shape[1]

        head_layers: list[nn.Module] = []
        if use_batchnorm:
            head_layers.append(nn.LayerNorm(concat_dim))
        in_dim = concat_dim
        for _ in range(dense_layers):
            head_layers.append(nn.Linear(in_dim, dense_units, bias=not use_batchnorm))
            if use_batchnorm:
                head_layers.append(nn.BatchNorm1d(dense_units))
            head_layers.append(nn.ReLU(inplace=False))
            if dropout > 0.0:
                head_layers.append(nn.Dropout(dropout))
            in_dim = dense_units
        head_layers.append(nn.Linear(in_dim, 1))
        self.head = nn.Sequential(*head_layers)

    def forward(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
        secondary_view: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # If passed a 3-channel local stack, slice primary channel 0 for faithful AstroNet
        if local_view.shape[1] > 1:
            local_view = local_view[:, :1, :]
        g = self.global_tower(global_view).flatten(1)
        loc = self.local_tower(local_view).flatten(1)
        fused = torch.cat([g, loc], dim=1)
        return self.head(fused).squeeze(-1)
