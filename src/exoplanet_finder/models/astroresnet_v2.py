"""ExoMiner++-inspired Multi-Modal Residual CNN (AstroResNetV2) with Modality Dropout.

Integrates the highest-ROI modalities established by Valizadegan et al. (2025, arXiv:2502.09790):
  1. Global folded flux [B, 1, 2001]
  2. Local + Odd + Even folded flux [B, 3, 201]
  3. Secondary eclipse view [B, 1, 201]
  4. Flux trend [B, 1, 301] (+0.026 PR-AUC in ExoMiner++ ablation)
  5. Unfolded local transit stack [B, 1, 10, 61] (+0.016 PR-AUC)
  6. Local BLS periodogram [B, 1, 256] (+0.014 PR-AUC)
  7. Phase-folded centroid motion [B, 2, 201] (separates background EBs)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from exoplanet_finder.models.astroresnet import _ResidualTower


class _Unfolded2DTower(nn.Module):
    """Compact 2D CNN scanning [B, 1, N_orbits, L_phase] for single-transit anomalies."""

    def __init__(self, out_channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(16, out_channels, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.out_dim = out_channels * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)
        avg_p = feat.mean(dim=(-2, -1))
        max_p = feat.amax(dim=(-2, -1))
        return torch.cat([avg_p, max_p], dim=1)


class AstroResNetV2(nn.Module):
    """Seven-branch Multi-Modal Exoplanet Vetting Network (~1.05M parameters)."""

    def __init__(
        self,
        kernel_size: int = 5,
        dropout: float = 0.3,
        modality_dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.use_multiview = True
        self.modality_dropout_p = float(modality_dropout_p)

        self.global_tower = _ResidualTower(1, [16, 32, 64, 128, 128], kernel_size=kernel_size)
        self.local_tower = _ResidualTower(3, [16, 32, 64], kernel_size=kernel_size)
        self.secondary_tower = _ResidualTower(1, [16, 32], kernel_size=kernel_size)
        self.trend_tower = _ResidualTower(1, [16, 32], kernel_size=kernel_size)
        self.unfolded_tower = _Unfolded2DTower(out_channels=32)
        self.periodogram_tower = _ResidualTower(1, [16, 32], kernel_size=kernel_size)
        self.centroid_tower = _ResidualTower(2, [16, 32], kernel_size=kernel_size)

        self.global_last_conv = self.global_tower.last_conv
        self.local_last_conv = self.local_tower.last_conv

        self.branch_dims = {
            "global": self.global_tower.out_dim,
            "local_odd_even": self.local_tower.out_dim,
            "secondary": self.secondary_tower.out_dim,
            "flux_trend": self.trend_tower.out_dim,
            "unfolded": self.unfolded_tower.out_dim,
            "periodogram": self.periodogram_tower.out_dim,
            "centroid": self.centroid_tower.out_dim,
        }
        total_dim = sum(self.branch_dims.values())

        self.head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Linear(total_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.67),
            nn.Linear(128, 1),
        )

    def _maybe_drop_modality(self, feat: torch.Tensor) -> torch.Tensor:
        if not self.training or self.modality_dropout_p <= 0.0:
            return feat
        keep_mask = (torch.rand(feat.shape[0], 1, device=feat.device) >= self.modality_dropout_p).float()
        return feat * keep_mask

    def extract_branch_embeddings(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
        secondary_view: torch.Tensor | None = None,
        flux_trend: torch.Tensor | None = None,
        unfolded_local: torch.Tensor | None = None,
        periodogram_view: torch.Tensor | None = None,
        centroid_view: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = global_view.shape[0]
        dev = global_view.device
        dtype = global_view.dtype

        if local_view.shape[1] == 1:
            local_view = local_view.repeat(1, 3, 1)

        sec = secondary_view if secondary_view is not None else torch.zeros(bsz, 1, 201, device=dev, dtype=dtype)
        tr = flux_trend if flux_trend is not None else torch.zeros(bsz, 1, 301, device=dev, dtype=dtype)
        unf = unfolded_local if unfolded_local is not None else torch.zeros(bsz, 1, 10, 61, device=dev, dtype=dtype)
        pg = periodogram_view if periodogram_view is not None else torch.zeros(bsz, 1, 256, device=dev, dtype=dtype)
        cen = centroid_view if centroid_view is not None else torch.zeros(bsz, 2, 201, device=dev, dtype=dtype)

        return {
            "global": self.global_tower(global_view),
            "local_odd_even": self.local_tower(local_view),
            "secondary": self._maybe_drop_modality(self.secondary_tower(sec)),
            "flux_trend": self._maybe_drop_modality(self.trend_tower(tr)),
            "unfolded": self._maybe_drop_modality(self.unfolded_tower(unf)),
            "periodogram": self._maybe_drop_modality(self.periodogram_tower(pg)),
            "centroid": self._maybe_drop_modality(self.centroid_tower(cen)),
        }

    def forward(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
        secondary_view: torch.Tensor | None = None,
        flux_trend: torch.Tensor | None = None,
        unfolded_local: torch.Tensor | None = None,
        periodogram_view: torch.Tensor | None = None,
        centroid_view: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embs = self.extract_branch_embeddings(
            global_view, local_view, secondary_view, flux_trend, unfolded_local, periodogram_view, centroid_view
        )
        fused = torch.cat(list(embs.values()), dim=1)
        return self.head(fused).squeeze(-1)

    @torch.no_grad()
    def compute_branch_attributions(
        self,
        global_view: torch.Tensor,
        local_view: torch.Tensor,
        secondary_view: torch.Tensor | None = None,
        flux_trend: torch.Tensor | None = None,
        unfolded_local: torch.Tensor | None = None,
        periodogram_view: torch.Tensor | None = None,
        centroid_view: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Leave-one-branch-out logit impact score for transparent scientific vetting."""
        was_training = self.training
        self.eval()
        try:
            embs = self.extract_branch_embeddings(
                global_view, local_view, secondary_view, flux_trend, unfolded_local, periodogram_view, centroid_view
            )
            keys = list(embs.keys())
            base_logit = float(self.head(torch.cat([embs[k] for k in keys], dim=1)).squeeze().item())
            deltas: dict[str, float] = {}
            for k in keys:
                ablated = [torch.zeros_like(embs[j]) if j == k else embs[j] for j in keys]
                abl_logit = float(self.head(torch.cat(ablated, dim=1)).squeeze().item())
                deltas[k] = abs(base_logit - abl_logit)
            total = sum(deltas.values()) + 1e-8
            return {k: round(v / total, 4) for k, v in deltas.items()}
        finally:
            self.train(was_training)
