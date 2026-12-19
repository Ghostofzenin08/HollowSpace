"""Unit tests for evaluation metrics, bootstrap CIs, slice analysis, and 1D Grad-CAM."""

from __future__ import annotations

import numpy as np

from exoplanet_finder.evaluation.error_analysis import slice_error_analysis
from exoplanet_finder.evaluation.gradcam import compute_1d_gradcam
from exoplanet_finder.evaluation.metrics import (
    bootstrap_metric_cis,
    compute_calibration_summary,
    compute_classification_metrics,
    paired_bootstrap_pr_auc_diff,
)
from exoplanet_finder.models.astronet import AstroNet1D
from exoplanet_finder.models.astroresnet import AstroResNet1D


def test_metrics_and_bootstrap_ci_ordering() -> None:
    rng = np.random.default_rng(42)
    y = np.array([1] * 40 + [0] * 120, dtype=np.int64)
    p_good = np.clip(np.where(y == 1, 0.82, 0.18) + rng.normal(0.0, 0.12, size=len(y)), 0.01, 0.99)
    p_weak = np.clip(np.where(y == 1, 0.55, 0.45) + rng.normal(0.0, 0.18, size=len(y)), 0.01, 0.99)

    m_good = compute_classification_metrics(y, p_good)
    assert m_good["pr_auc"] > 0.90
    assert m_good["roc_auc"] > 0.95
    assert 0.0 <= m_good["ece"] <= 1.0

    cis = bootstrap_metric_cis(y, p_good, n_boot=200)
    assert cis["pr_auc"]["ci_low"] <= cis["pr_auc"]["mean"] <= cis["pr_auc"]["ci_high"]
    assert "ece" in cis

    groups = np.repeat(np.arange(32), 5)
    cis_grp = bootstrap_metric_cis(y, p_good, n_boot=100, groups=groups)
    assert cis_grp["pr_auc"]["ci_low"] <= cis_grp["pr_auc"]["ci_high"]

    cal = compute_calibration_summary(y, np.log(p_good / (1.0 - p_good)), temperature=1.0, bias=0.0)
    assert cal["ece_cal"] == cal["ece_uncal"]

    diff = paired_bootstrap_pr_auc_diff(y, p_weak, p_good, n_boot=200, groups=groups)
    assert diff["mean_diff_b_minus_a"] > 0.1
    assert diff["p_value"] < 0.05


def test_slice_error_analysis_breaks_down_afp_vs_ntp() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.1, 0.8, 0.05, 0.15])
    av = np.array(["PC", "PC", "AFP", "AFP", "NTP", "NTP"])
    slices = slice_error_analysis(y, p, av)
    assert slices["by_av_training_set"]["PC"]["recovery_rate"] == 0.5
    assert slices["by_av_training_set"]["AFP"]["rejection_rate"] == 0.5
    assert slices["by_av_training_set"]["NTP"]["rejection_rate"] == 1.0


def test_1d_gradcam_shapes_and_bounds() -> None:
    g = np.random.randn(2001).astype(np.float32)
    loc = np.random.randn(201).astype(np.float32)
    odd = np.random.randn(201).astype(np.float32)
    even = np.random.randn(201).astype(np.float32)
    sec = np.random.randn(201).astype(np.float32)

    for model in [AstroResNet1D(use_multiview=True), AstroNet1D()]:
        cams = compute_1d_gradcam(model, g, loc, odd, even, sec, device="cpu")
        assert cams["global_cam"].shape == (2001,)
        assert cams["local_cam"].shape == (201,)
        assert np.all(np.isfinite(cams["global_cam"]))
        assert np.all(np.isfinite(cams["local_cam"]))
        assert float(cams["global_cam"].min()) >= 0.0 and float(cams["global_cam"].max()) <= 1.0
        assert float(cams["local_cam"].min()) >= 0.0 and float(cams["local_cam"].max()) <= 1.0
