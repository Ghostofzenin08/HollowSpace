"""Loss functions for imbalanced exoplanet transit classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    """Binary Focal Loss with logits for hard eclipsing-binary negative mining."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return loss.mean()


def build_loss(loss_name: str = "bce", pos_weight: float | None = None) -> nn.Module:
    """Create BCEWithLogitsLoss (with optional pos_weight) or BinaryFocalLoss."""
    if loss_name.lower() == "focal":
        return BinaryFocalLoss()
    pw_tensor = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight is not None else None
    return nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
