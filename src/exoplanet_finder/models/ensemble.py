"""Model factory, multi-seed ensemble loader, and post-hoc temperature calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from exoplanet_finder.models.astronet import AstroNet1D
from exoplanet_finder.models.astroresnet import AstroResNet1D


def build_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate AstroNet1D or AstroResNet1D from config dict."""
    name = model_cfg["name"].lower()
    if name == "astronet_1d":
        return AstroNet1D(
            global_bins=int(model_cfg.get("global_bins", 2001)),
            local_bins=int(model_cfg.get("local_bins", 201)),
            global_num_blocks=int(model_cfg.get("global_num_blocks", 5)),
            global_block_size=int(model_cfg.get("global_block_size", 2)),
            global_initial_filters=int(model_cfg.get("global_initial_filters", 16)),
            global_kernel_size=int(model_cfg.get("global_kernel_size", 5)),
            global_pool_size=int(model_cfg.get("global_pool_size", 5)),
            global_pool_stride=int(model_cfg.get("global_pool_stride", 2)),
            local_num_blocks=int(model_cfg.get("local_num_blocks", 2)),
            local_block_size=int(model_cfg.get("local_block_size", 2)),
            local_initial_filters=int(model_cfg.get("local_initial_filters", 16)),
            local_kernel_size=int(model_cfg.get("local_kernel_size", 5)),
            local_pool_size=int(model_cfg.get("local_pool_size", 7)),
            local_pool_stride=int(model_cfg.get("local_pool_stride", 2)),
            dense_layers=int(model_cfg.get("dense_layers", 4)),
            dense_units=int(model_cfg.get("dense_units", 512)),
            dropout=float(model_cfg.get("dropout", 0.0)),
            use_batchnorm=bool(model_cfg.get("use_batchnorm", False)),
        )
    if name == "astroresnet_1d":
        return AstroResNet1D(
            use_multiview=bool(model_cfg.get("use_multiview", True)),
            global_channels=model_cfg.get("global_channels"),
            local_channels=model_cfg.get("local_channels"),
            secondary_channels=model_cfg.get("secondary_channels"),
            kernel_size=int(model_cfg.get("kernel_size", 5)),
            head_dims=model_cfg.get("head_dims"),
            dropout=float(model_cfg.get("dropout", 0.3)),
        )
    raise ValueError(f"Unknown model name: {name}")


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit optimal positive temperature T minimizing validation binary cross-entropy."""
    logits = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.float64)

    def nll(temp: float) -> float:
        scaled = logits / max(temp, 1e-4)
        # Numerically stable binary cross-entropy from logits
        return float(np.mean(np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))))

    res = minimize_scalar(nll, bounds=(0.15, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0


def fit_platt_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> tuple[float, float]:
    """Fit 2-parameter affine calibration (T, bias) for class-weighted models: sigmoid((z + b) / T)."""
    logits = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        temp = max(float(params[0]), 1e-4)
        bias = float(params[1])
        scaled = (logits + bias) / temp
        return float(np.mean(np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))))

    res = minimize(
        nll,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        bounds=[(0.15, 5.0), (-5.0, 5.0)],
        method="L-BFGS-B",
    )
    if res.success:
        return float(res.x[0]), float(res.x[1])
    return fit_temperature_scaling(logits, y), 0.0


def apply_temperature(logits: np.ndarray, temperature: float, bias: float = 0.0) -> np.ndarray:
    """Convert raw logits into calibrated probabilities."""
    z = np.asarray(logits, dtype=np.float64) + float(bias)
    return expit(z / max(float(temperature), 1e-4)).astype(np.float32)


def find_optimal_f1_threshold(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    grid_size: int = 181,
) -> float:
    """Select F1-maximizing operating threshold strictly on the validation fold."""
    y = np.asarray(val_labels, dtype=np.int64)
    p = np.asarray(val_probs, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5

    thresholds = np.linspace(0.05, 0.95, grid_size)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in thresholds:
        pred = p >= thr
        tp = float(np.sum(pred & (y == 1)))
        fp = float(np.sum(pred & (y == 0)))
        fn = float(np.sum((~pred) & (y == 1)))
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0.0 else 0.0
        # Break exact ties closer to 0.5
        if f1 > best_f1 + 1e-9 or (abs(f1 - best_f1) <= 1e-9 and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_f1 = f1
            best_thr = float(thr)
    return round(best_thr, 4)


class ExoplanetEnsemble:
    """K-model PyTorch ensemble with calibrated mean probabilities and epistemic uncertainty."""

    def __init__(
        self,
        models: list[nn.Module],
        temperature: float = 1.0,
        bias: float = 0.0,
        use_multiview: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.models = [m.to(self.device).eval() for m in models]
        self.temperature = float(temperature)
        self.bias = float(bias)
        self.use_multiview = bool(use_multiview)

    @classmethod
    def from_checkpoint_dir(
        cls, checkpoint_dir: str | Path, device: torch.device | str = "cpu"
    ) -> ExoplanetEnsemble:
        ckpt_dir = Path(checkpoint_dir)
        meta = json.loads((ckpt_dir / "ensemble_meta.json").read_text(encoding="utf-8"))
        model_cfg = meta["model_config"]
        models: list[nn.Module] = []
        for ckpt_name in meta["checkpoints"]:
            m = build_model(model_cfg)
            state = torch.load(ckpt_dir / ckpt_name, map_location=device, weights_only=True)
            m.load_state_dict(state)
            models.append(m)
        return cls(
            models=models,
            temperature=float(meta.get("temperature", 1.0)),
            bias=float(meta.get("calibration_bias", 0.0)),
            use_multiview=bool(model_cfg.get("use_multiview", False)),
            device=device,
        )

    @torch.no_grad()
    def predict_views(
        self,
        global_view: np.ndarray,
        local_view: np.ndarray,
        odd_view: np.ndarray | None = None,
        even_view: np.ndarray | None = None,
        secondary_view: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Predict calibrated planet probability and ensemble std for a single TCE."""
        g_t = torch.from_numpy(np.asarray(global_view, dtype=np.float32)[None, None, :]).to(self.device)
        if self.use_multiview and odd_view is not None and even_view is not None:
            l_arr = np.stack([local_view, odd_view, even_view], axis=0).astype(np.float32)[None, :, :]
            sec_arr = (
                np.asarray(secondary_view, dtype=np.float32)[None, None, :]
                if secondary_view is not None
                else np.zeros((1, 1, len(local_view)), dtype=np.float32)
            )
            l_t = torch.from_numpy(l_arr).to(self.device)
            s_t: torch.Tensor | None = torch.from_numpy(sec_arr).to(self.device)
        else:
            l_t = torch.from_numpy(np.asarray(local_view, dtype=np.float32)[None, None, :]).to(self.device)
            s_t = None

        member_logits = []
        member_probs = []
        for m in self.models:
            logit = float(m(g_t, l_t, s_t).cpu().item())
            member_logits.append(logit)
            member_probs.append(float(apply_temperature(np.array([logit]), self.temperature, self.bias)[0]))

        mean_logit = float(np.mean(member_logits))
        cal_prob = float(apply_temperature(np.array([mean_logit]), self.temperature, self.bias)[0])
        return {
            "probability": cal_prob,
            "mean_member_prob": float(np.mean(member_probs)),
            "std_member_prob": float(np.std(member_probs)),
            "mean_logit": mean_logit,
            "n_members": len(self.models),
        }
