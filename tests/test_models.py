"""Unit tests for AstroNet1D, AstroResNet1D, losses, and temperature calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from exoplanet_finder.models.astronet import AstroNet1D
from exoplanet_finder.models.astroresnet import AstroResNet1D
from exoplanet_finder.models.ensemble import (
    apply_temperature,
    find_optimal_f1_threshold,
    fit_platt_scaling,
    fit_temperature_scaling,
)
from exoplanet_finder.training.losses import build_loss


def test_astronet1d_forward_backward_and_gradcam_hooks() -> None:
    for use_bn in (False, True):
        model = AstroNet1D(use_batchnorm=use_bn)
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


def test_platt_scaling_removes_prior_shift_and_threshold_finder() -> None:
    rng = np.random.default_rng(11)
    true_logits = rng.normal(-1.2, 1.5, size=600)
    true_probs = 1.0 / (1.0 + np.exp(-true_logits))
    labels = (rng.random(size=600) < true_probs).astype(np.int64)
    # Simulate pos_weight=+1.22 prior bias
    biased_logits = true_logits + 1.22

    temp, bias = fit_platt_scaling(biased_logits, labels)
    assert bias < -0.5, f"Expected negative bias correction, got {bias}"
    probs_cal = apply_temperature(biased_logits, temp, bias=bias)
    thr = find_optimal_f1_threshold(probs_cal, labels)
    assert 0.15 <= thr <= 0.85


def test_end_to_end_training_and_onnx_batch_parity(tmp_path: Path) -> None:
    from exoplanet_finder.data.mast_stream import write_multiview_h5
    from exoplanet_finder.inference.onnx_export import export_ensemble_to_onnx
    from exoplanet_finder.training.train import train_ensemble

    rng = np.random.default_rng(5)
    records = []
    for split_name, n in [("train", 16), ("val", 8), ("test", 8)]:
        for i in range(n):
            label = 1 if i % 2 == 0 else 0
            g = rng.normal(0.0, 0.05, size=2001).astype(np.float32)
            loc = rng.normal(0.0, 0.05, size=201).astype(np.float32)
            odd = loc.copy()
            even = loc.copy()
            sec = rng.normal(0.0, 0.05, size=201).astype(np.float32)
            if label == 1:
                g[995:1006] -= 1.0
                loc[95:106] -= 1.0
                odd[95:106] -= 1.0
                even[95:106] -= 1.0
            else:
                g[995:1006] -= 1.0
                odd[95:106] -= 1.0
                even[95:106] -= 0.4
                sec[95:106] -= 0.5
            records.append(
                {
                    "tce_id": f"{split_name}_{i}_01",
                    "kepid": 1000 + len(records),
                    "label": label,
                    "av_training_set": "PC" if label == 1 else "AFP",
                    "split": split_name,
                    "random_tce_split": split_name,
                    "tce_period": np.float32(5.0),
                    "tce_duration": np.float32(2.5),
                    "tce_depth": np.float32(1000.0),
                    "tce_model_snr": np.float32(20.0),
                    "global_view": g,
                    "local_view": loc,
                    "odd_view": odd,
                    "even_view": even,
                    "secondary_view": sec,
                }
            )
    h5_path = tmp_path / "tiny_mv.h5"
    write_multiview_h5(h5_path, records, compression_opts=1)

    meta_2v = train_ensemble(
        "configs/astroresnet_2view.yaml",
        h5_path=h5_path,
        epochs_override=2,
        ensemble_size_override=1,
        checkpoint_dir_override=tmp_path / "ckpt_2v",
        min_epochs_override=2,
    )
    assert meta_2v["calibration_method"] == "temperature"
    assert meta_2v["test_class_counts"]["N_PC"] == 4
    assert meta_2v["test_class_counts"]["N_AFP"] == 4

    onnx_meta = export_ensemble_to_onnx(
        tmp_path / "ckpt_2v", tmp_path / "onnx_2v", h5_path=h5_path, parity_samples=8
    )
    assert onnx_meta["batch_max_prob_diff"] < 1e-4
