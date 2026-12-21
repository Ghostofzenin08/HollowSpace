"""Publication-quality plots for light curves, PR/ROC/calibration curves, and 1D Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from exoplanet_finder.data.preprocessing import LightCurveViews

matplotlib.use("Agg")


def plot_pr_roc_calibration(
    model_preds: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: str | Path,
) -> Path:
    """Plot side-by-side Precision-Recall, ROC, and Calibration curves across models."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=150)
    colors = ["#7f8c8d", "#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#c0392b"]

    for idx, (name, (y_true, y_prob)) in enumerate(model_preds.items()):
        c = colors[idx % len(colors)]
        y = np.asarray(y_true, dtype=np.int64)
        p = np.asarray(y_prob, dtype=np.float64)
        if len(np.unique(y)) < 2:
            continue

        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        axes[0].plot(rec, prec, lw=2.0, color=c, label=f"{name} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        axes[1].plot(fpr, tpr, lw=2.0, color=c, label=f"{name} (AUC={auc:.3f})")

        if name != "dummy_stratified":
            n_bins = min(8, max(2, len(y) // 2))
            try:
                frac_pos, mean_pred = calibration_curve(y, np.clip(p, 0, 1), n_bins=n_bins, strategy="quantile")
            except ValueError:
                frac_pos, mean_pred = calibration_curve(y, np.clip(p, 0, 1), n_bins=n_bins, strategy="uniform")
            axes[2].plot(mean_pred, frac_pos, marker="o", lw=1.8, color=c, label=name)

    # Mark Shallue & Vanderburg (2018) published reference operating point (Fig 6: R=0.95 @ P=0.90)
    axes[0].scatter([0.95], [0.90], marker="*", s=160, color="#e74c3c", zorder=5, label="AstroNet 2018 Ref (0.95@0.90)")
    axes[0].set_title("Precision-Recall Curve (Primary)", fontweight="bold")
    axes[0].set_xlabel("Recall (Planet Recovery)")
    axes[0].set_ylabel("Precision")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower left")

    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.35)
    axes[1].set_title("ROC Curve", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8, loc="lower right")

    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.45, label="Perfect Calibration")
    axes[2].set_title("Probability Calibration (Reliability)", fontweight="bold")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Planet Fraction")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_gradcam_inspection(
    views: LightCurveViews,
    probability: float,
    std_prob: float,
    global_cam: np.ndarray,
    local_cam: np.ndarray,
    title: str,
    subtitle: str,
    out_path: str | Path,
) -> Path:
    """Render a 3-panel astrophysical inspection + 1D Grad-CAM saliency dashboard figure."""
    fig = plt.figure(figsize=(13.5, 7.2), dpi=150)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.22)

    ax_g = fig.add_subplot(gs[0, :])
    ax_l = fig.add_subplot(gs[1, 0])
    ax_oe = fig.add_subplot(gs[1, 1])

    # Top panel: Global View (2001 bins) + Grad-CAM shading
    phase_g = np.linspace(-0.5, 0.5, len(views.global_view))
    ax_g.imshow(
        global_cam[None, :],
        extent=[-0.5, 0.5, float(np.min(views.global_view)) - 0.15, float(np.max(views.global_view)) + 0.15],
        aspect="auto",
        cmap="YlOrRd",
        alpha=0.38,
        vmin=0.0,
        vmax=1.0,
    )
    ax_g.plot(phase_g, views.global_view, ".", ms=2.2, color="#1a252f", alpha=0.85, label="Binned Global Flux")
    ax_g.axvline(0.0, color="#2980b9", ls="--", lw=1.0, alpha=0.6, label="Primary Transit (Phase 0)")
    ax_g.set_title(
        f"{title}  |  P(Planet) = {probability:.3f} ± {std_prob:.3f}\n{subtitle}",
        fontweight="bold",
        fontsize=11,
    )
    ax_g.set_xlabel("Orbital Phase (Fraction of Period)")
    ax_g.set_ylabel("Normalized Flux")
    ax_g.legend(loc="lower right", fontsize=8)
    ax_g.grid(alpha=0.2)

    # Bottom-left: Local View (201 bins) + Grad-CAM shading
    phase_l = np.linspace(-4.0, 4.0, len(views.local_view))
    ax_l.imshow(
        local_cam[None, :],
        extent=[-4.0, 4.0, float(np.min(views.local_view)) - 0.15, float(np.max(views.local_view)) + 0.15],
        aspect="auto",
        cmap="YlOrRd",
        alpha=0.40,
        vmin=0.0,
        vmax=1.0,
    )
    ax_l.plot(phase_l, views.local_view, "o-", ms=2.5, lw=1.1, color="#1a252f", label="Local Transit View")
    ax_l.set_title("Local View (±4 Transit Durations) + 1D Grad-CAM", fontweight="bold", fontsize=10)
    ax_l.set_xlabel("Time from Transit Center (Transit Durations)")
    ax_l.set_ylabel("Normalized Flux")
    ax_l.grid(alpha=0.2)

    # Bottom-right: Odd vs Even + Secondary Eclipse diagnostic
    ax_oe.plot(phase_l, views.odd_view, "-", lw=1.4, color="#2980b9", alpha=0.9, label="Odd Transits")
    ax_oe.plot(phase_l, views.even_view, "--", lw=1.4, color="#e67e22", alpha=0.9, label="Even Transits")
    ax_oe.plot(phase_l, views.secondary_view, "-", lw=1.2, color="#c0392b", alpha=0.75, label="Secondary (Phase 0.5)")
    ax_oe.axhline(0.0, color="gray", lw=0.8, alpha=0.4)
    ax_oe.set_title("Eclipsing Binary Diagnostics (Odd/Even & Secondary)", fontweight="bold", fontsize=10)
    ax_oe.set_xlabel("Offset from Center (Transit Durations)")
    ax_oe.set_ylabel("Normalized Flux (Primary Scale)")
    ax_oe.legend(loc="lower right", fontsize=8)
    ax_oe.grid(alpha=0.2)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_kepler90i_vs_eclipsing_binary(
    planet_item: dict,
    eb_item: dict,
    out_path: str | Path,
) -> Path:
    """Create side-by-side portfolio hero figure comparing Kepler-90i vs an Eclipsing Binary."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 7.6), dpi=160)

    for col, (item, accent) in enumerate([(planet_item, "#27ae60"), (eb_item, "#c0392b")]):
        views: LightCurveViews = item["views"]
        g_cam = item["gradcam"]["global_cam"]
        l_cam = item["gradcam"]["local_cam"]
        prob = item["prediction"]["probability"]
        std = item["prediction"]["std_member_prob"]

        phase_g = np.linspace(-0.5, 0.5, len(views.global_view))
        ax_top = axes[0, col]
        ax_top.imshow(
            g_cam[None, :],
            extent=[-0.5, 0.5, float(np.min(views.global_view)) - 0.15, float(np.max(views.global_view)) + 0.15],
            aspect="auto",
            cmap="YlOrRd",
            alpha=0.38,
            vmin=0.0,
            vmax=1.0,
        )
        ax_top.plot(phase_g, views.global_view, ".", ms=2.0, color="#1a252f")
        ax_top.set_title(
            f"{item['name']} (KIC {item['kepid']})\nModel P(Planet) = {prob:.3f} ± {std:.3f}",
            fontweight="bold",
            color=accent,
            fontsize=11,
        )
        ax_top.set_xlabel("Orbital Phase")
        ax_top.set_ylabel("Global Normalized Flux")
        ax_top.grid(alpha=0.2)

        phase_l = np.linspace(-4.0, 4.0, len(views.local_view))
        ax_bot = axes[1, col]
        ax_bot.imshow(
            l_cam[None, :],
            extent=[-4.0, 4.0, float(np.min(views.local_view)) - 0.15, float(np.max(views.local_view)) + 0.15],
            aspect="auto",
            cmap="YlOrRd",
            alpha=0.35,
            vmin=0.0,
            vmax=1.0,
        )
        ax_bot.plot(phase_l, views.local_view, "k-", lw=1.6, label="Local Transit")
        ax_bot.plot(phase_l, views.odd_view, "--", lw=1.1, color="#2980b9", alpha=0.85, label="Odd")
        ax_bot.plot(phase_l, views.even_view, ":", lw=1.2, color="#e67e22", alpha=0.85, label="Even")
        ax_bot.set_title("Local Transit + Odd/Even Overlay + 1D Grad-CAM", fontsize=10)
        ax_bot.set_xlabel("Time from Transit Center (Durations)")
        ax_bot.set_ylabel("Local Normalized Flux")
        ax_bot.legend(loc="lower right", fontsize=8)
        ax_bot.grid(alpha=0.2)

    fig.suptitle(
        "Exoplanet Finder 1D CNN: Out-of-Sample Kepler-90i Recovery vs. Eclipsing Binary Rejection",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
