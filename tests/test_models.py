"""Unit tests for AstroNet1D, AstroResNet1D, losses, and temperature calibration."""

from __future__ import annotations

import numpy as np
import torch

from exoplanet_finder.models.astronet import AstroNet1D
from exoplanet_finder.models.astroresnet import AstroResNet1D
from exoplanet_finder.models.ensemble import apply_temperature, fit_temperature_scaling
from exoplanet_finder.training.losses import build_loss


def test_astronet1d_forward_backward_and_gradcam_hooks() -> None:
    model = AstroNet1D()
    g = torch.randn(4, 1, 2001)
    loc = torch.randn(4, 1, 201)
    logits = model(g, loc)
    assert logits.shape == (4,)
    assert isinstance(model.global_last_conv, torch.nn.Conv1d)
    assert isinstance(model.local_last_conv, torch.nn.Conv1d)

    loss = build_loss("bce")(logits, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    loss.backward()
    assert model.global_last_conv.weight.grad is not None


def test_astroresnet1d_multiview_compact_budget_and_backward() -> None:
    model = AstroResNet1D(use_multiview=True)
    n_params = sum(p.numel() for p in model.parameters())
    # Must remain compact (< 1.5M parameters vs ~10M in original AstroNet)
    assert n_params < 1_500_000, f"Unexpectedly large AstroResNet1D: {n_params} params"

    g = torch.randn(4, 1, 2001)
    loc = torch.randn(4, 3, 201)
    sec = torch.randn(4, 1, 201)
    logits = model(g, loc, sec)
    assert logits.shape == (4,)

    loss = build_loss("focal")(logits, torch.tensor([1.0, 0.0, 0.0, 1.0]))
    loss.backward()
    assert model.local_last_conv.weight.grad is not None


def test_temperature_scaling_improves_overconfident_nll() -> None:
    rng = np.random.default_rng(7)
    true_logits = rng.normal(0.0, 1.5, size=500)
    true_probs = 1.0 / (1.0 + np.exp(-true_logits))
    labels = (rng.random(size=500) < true_probs).astype(np.int64)
    # Artificially overconfident logits (4x temperature inflation)
    raw_logits = 4.0 * true_logits

    temp = fit_temperature_scaling(raw_logits, labels)
    assert temp > 2.0, f"Expected T > 2.0 for 4x overconfident logits, got {temp}"

    probs_cal = apply_temperature(raw_logits, temp)
    assert np.all((probs_cal > 0.0) & (probs_cal < 1.0))
