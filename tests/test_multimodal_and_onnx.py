"""Unit tests for AstroResNet1D (2-view vs 5-view), Precision@k, diagnostics, and ONNX parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from exoplanet_finder.data.diagnostics import (
    build_traffic_light_scorecard,
    extract_diagnostic_channels,
)
from exoplanet_finder.data.preprocessing import generate_views
from exoplanet_finder.evaluation.metrics import precision_at_k
from exoplanet_finder.inference.onnx_ensemble import OnnxExoplanetEnsemble
from exoplanet_finder.inference.onnx_export import export_ensemble_to_onnx
from exoplanet_finder.models.astroresnet import AstroResNet1D


def test_astroresnet1d_2view_and_5view_variants() -> None:
    g = torch.randn(2, 1, 2001)
    loc_2 = torch.randn(2, 1, 201)
    loc_5 = torch.randn(2, 3, 201)
    sec = torch.randn(2, 1, 201)

    model_2v = AstroResNet1D(use_multiview=False)
    out_2v = model_2v(g, loc_2)
    assert out_2v.shape == (2,)
    out_2v.sum().backward()

    model_5v = AstroResNet1D(use_multiview=True)
    out_5v = model_5v(g, loc_5, sec)
    assert out_5v.shape == (2,)
    out_5v.sum().backward()
    assert sum(p.numel() for p in model_5v.parameters()) > sum(p.numel() for p in model_2v.parameters())


def test_diagnostics_and_traffic_light_scorecard() -> None:
    t = np.arange(0.0, 60.0, 0.02043)
    p, t0, dur = 5.0, 2.0, 3.0
    folded = ((t - t0 + 0.5 * p) % p) - 0.5 * p
    f = 1.0 - np.where(np.abs(folded) <= (dur / 48.0), 0.004, 0.0)
    cx = np.random.default_rng(1).normal(0.0, 0.002, size=len(t))
    cy = np.random.default_rng(2).normal(0.0, 0.002, size=len(t))

    views = generate_views(t, f, period=p, t0=t0, duration_hours=dur, detrend=False)
    diag = extract_diagnostic_channels(
        time=t,
        detrended_flux=f,
        trend_flux=np.ones_like(f),
        period=p,
        t0=t0,
        duration_hours=dur,
        centroid_x=cx,
        centroid_y=cy,
    )
    assert diag.flux_trend.shape == (301,)
    assert diag.unfolded_local.shape == (10, 61)
    assert diag.periodogram_view.shape == (256,)
    assert diag.centroid_view.shape == (2, 201)
    assert diag.has_centroids is True

    cards = build_traffic_light_scorecard(views, diag)
    assert len(cards) == 6
    assert {c["id"] for c in cards} == {
        "transit_shape",
        "odd_even",
        "secondary_eclipse",
        "centroid_offset",
        "unfolded_consistency",
        "period_alias",
    }


def test_precision_at_k() -> None:
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.99, 0.95, 0.80, 0.70, 0.20, 0.10])
    assert precision_at_k(y, p, 2) == 1.0
    assert abs(precision_at_k(y, p, 4) - 0.75) < 1e-6


def test_onnx_export_and_runtime_parity(tmp_path: Path) -> None:
    ckpt_dir = Path("artifacts/checkpoints/astroresnet")
    if not (ckpt_dir / "ensemble_meta.json").exists():
        return
    meta = export_ensemble_to_onnx(ckpt_dir, tmp_path / "onnx_out")
    assert meta["max_parity_diff"] < 1e-4

    ort_ens = OnnxExoplanetEnsemble(tmp_path / "onnx_out")
    pred = ort_ens.predict_views(
        np.zeros(2001, dtype=np.float32),
        np.zeros(201, dtype=np.float32),
        np.zeros(201, dtype=np.float32),
        np.zeros(201, dtype=np.float32),
        np.zeros(201, dtype=np.float32),
    )
    assert 0.0 <= pred["probability"] <= 1.0
    assert pred["latency_ms"] < 250.0
