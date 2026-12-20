"""Slice-based astrophysical error analysis (AFP vs NTP, SNR & depth tiers, failure gallery)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from exoplanet_finder.evaluation.metrics import (
    bootstrap_metric_cis,
    compute_classification_metrics,
    paired_bootstrap_pr_auc_diff,
)
from exoplanet_finder.utils import setup_logging

logger = logging.getLogger(__name__)


def slice_error_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    av_class: np.ndarray,
    snr: np.ndarray | None = None,
    depth: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Break down performance by false-positive subtype (AFP vs NTP), SNR, and transit depth."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pred = (p >= threshold).astype(np.int64)
    av = np.asarray([str(x) for x in av_class])

    by_class: dict[str, Any] = {}
    for cls in ["PC", "AFP", "NTP"]:
        mask = av == cls
        n_cls = int(mask.sum())
        if n_cls == 0:
            continue
        if cls == "PC":
            rate = float(np.mean(pred[mask] == 1))
            by_class[cls] = {"count": n_cls, "recovery_rate": rate, "mean_prob": float(np.mean(p[mask]))}
        else:
            rate = float(np.mean(pred[mask] == 0))
            by_class[cls] = {"count": n_cls, "rejection_rate": rate, "mean_prob": float(np.mean(p[mask]))}

    snr_slices: dict[str, Any] = {}
    if snr is not None and np.isfinite(snr).any():
        snr_arr = np.asarray(snr, dtype=np.float64)
        bins = [("low_snr_<10", 0.0, 10.0), ("mid_snr_10_25", 10.0, 25.0), ("high_snr_>=25", 25.0, 1e9)]
        for label_b, lo, hi in bins:
            m = np.isfinite(snr_arr) & (snr_arr >= lo) & (snr_arr < hi)
            if int(m.sum()) >= 3:
                snr_slices[label_b] = compute_classification_metrics(y[m], p[m], threshold=threshold)

    depth_slices: dict[str, Any] = {}
    if depth is not None and np.isfinite(depth).any():
        d_arr = np.asarray(depth, dtype=np.float64)
        bins = [("shallow_<500ppm", 0.0, 500.0), ("medium_500_2500ppm", 500.0, 2500.0), ("deep_>=2500ppm", 2500.0, 1e9)]
        for label_b, lo, hi in bins:
            m = np.isfinite(d_arr) & (d_arr >= lo) & (d_arr < hi)
            if int(m.sum()) >= 3:
                depth_slices[label_b] = compute_classification_metrics(y[m], p[m], threshold=threshold)

    # Identify highest-confidence errors for visual inspection
    fp_idx = np.where((y == 0) & (pred == 1))[0]
    fn_idx = np.where((y == 1) & (pred == 0))[0]
    top_fp = fp_idx[np.argsort(-p[fp_idx])][:10].tolist()
    top_fn = fn_idx[np.argsort(p[fn_idx])][:10].tolist()

    return {
        "by_av_training_set": by_class,
        "by_snr_bucket": snr_slices,
        "by_depth_bucket": depth_slices,
        "top_false_positive_indices": top_fp,
        "top_false_negative_indices": top_fn,
    }


def generate_comparison_report(
    prediction_files: dict[str, Path],
    output_json: Path,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compare all baseline and 1D CNN models on identical test predictions."""
    report: dict[str, Any] = {"dataset_summary": {}, "models": {}, "pairwise_tests": {}}
    loaded: dict[str, dict[str, np.ndarray]] = {}

    for name, npz_path in prediction_files.items():
        if not npz_path.exists():
            logger.warning("Skipping missing prediction archive: %s", npz_path)
            continue
        data = dict(np.load(npz_path, allow_pickle=True))
        loaded[name] = data

        y_test = data["test_labels"]
        p_test = data["test_probs"]
        av_arr = np.asarray([str(x) for x in data["test_av_class"]])
        groups = data.get("test_kepid")
        if not report["dataset_summary"]:
            report["dataset_summary"] = {
                "n_test_tces": int(len(y_test)),
                "n_test_kepids": int(len(np.unique(groups))) if groups is not None else None,
                "N_PC": int(np.sum(av_arr == "PC")),
                "N_AFP": int(np.sum(av_arr == "AFP")),
                "N_NTP": int(np.sum(av_arr == "NTP")),
            }

        val_thr_arr = data.get("val_optimal_threshold")
        val_thr = float(val_thr_arr[0]) if val_thr_arr is not None and len(val_thr_arr) > 0 else None

        metrics = compute_classification_metrics(
            y_test, p_test, threshold=0.5, val_optimal_threshold=val_thr
        )
        cis = bootstrap_metric_cis(y_test, p_test, n_boot=n_boot, groups=groups)
        slices = slice_error_analysis(
            y_test,
            p_test,
            av_class=data["test_av_class"],
            snr=data.get("test_snr"),
            depth=data.get("test_depth"),
        )
        entry: dict[str, Any] = {
            "test_metrics": metrics,
            "bootstrap_95_ci": cis,
            "slice_analysis": slices,
        }
        meta_path = npz_path.parent / "ensemble_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            entry["calibration_summary"] = {
                "calibration_method": meta.get("calibration_method", "temperature"),
                "temperature": meta.get("temperature", 1.0),
                "calibration_bias": meta.get("calibration_bias", 0.0),
                "val_calibration": meta.get("val_calibration"),
                "test_calibration": meta.get("test_calibration"),
                "n_params": meta.get("n_params"),
            }
        report["models"][name] = entry

    # Paired star-cluster bootstrap comparisons against winning 5-view AstroResNet-1D
    pairs = [
        ("logistic_regression_views", "astroresnet_1d"),
        ("lightgbm_physics", "astroresnet_1d"),
        ("astronet_1d", "astroresnet_1d"),
        ("astroresnet_1d_2view", "astroresnet_1d"),
    ]
    for a, b in pairs:
        if a in loaded and b in loaded and len(loaded[a]["test_labels"]) == len(loaded[b]["test_labels"]):
            report["pairwise_tests"][f"{b}_vs_{a}"] = paired_bootstrap_pr_auc_diff(
                loaded[a]["test_labels"],
                loaded[a]["test_probs"],
                loaded[b]["test_probs"],
                n_boot=n_boot,
                groups=loaded[a].get("test_kepid"),
            )

    if "astroresnet_1d_2view" in report["models"] and "astroresnet_1d" in report["models"]:
        m2 = report["models"]["astroresnet_1d_2view"]
        m5 = report["models"]["astroresnet_1d"]
        sl2 = m2["slice_analysis"]["by_av_training_set"]
        sl5 = m5["slice_analysis"]["by_av_training_set"]
        tm2 = m2["test_metrics"]
        tm5 = m5["test_metrics"]
        afp_cnt = int(sl5.get("AFP", {}).get("count", 0))
        afp_rej_2 = float(sl2.get("AFP", {}).get("rejection_rate", 0.0))
        afp_rej_5 = float(sl5.get("AFP", {}).get("rejection_rate", 0.0))
        ntp_rej_2 = float(sl2.get("NTP", {}).get("rejection_rate", 0.0))
        ntp_rej_5 = float(sl5.get("NTP", {}).get("rejection_rate", 0.0))
        pc_rec_2 = float(sl2.get("PC", {}).get("recovery_rate", 0.0))
        pc_rec_5 = float(sl5.get("PC", {}).get("recovery_rate", 0.0))
        report["multiview_ablation_delta"] = {
            "pr_auc_2view": float(tm2["pr_auc"]),
            "pr_auc_5view": float(tm5["pr_auc"]),
            "pr_auc_delta": float(tm5["pr_auc"] - tm2["pr_auc"]),
            "roc_auc_2view": float(tm2["roc_auc"]),
            "roc_auc_5view": float(tm5["roc_auc"]),
            "roc_auc_delta": float(tm5["roc_auc"] - tm2["roc_auc"]),
            "afp_count": afp_cnt,
            "afp_rejection_2view": afp_rej_2,
            "afp_rejection_5view": afp_rej_5,
            "afp_rejection_delta": afp_rej_5 - afp_rej_2,
            "afp_additional_rejected": int(round((afp_rej_5 - afp_rej_2) * afp_cnt)),
            "ntp_rejection_2view": ntp_rej_2,
            "ntp_rejection_5view": ntp_rej_5,
            "ntp_rejection_delta": ntp_rej_5 - ntp_rej_2,
            "pc_recovery_2view": pc_rec_2,
            "pc_recovery_5view": pc_rec_5,
            "pc_recovery_delta": pc_rec_5 - pc_rec_2,
            "ece_2view": float(tm2["ece"]),
            "ece_5view": float(tm5["ece"]),
            "brier_2view": float(tm2["brier_score"]),
            "brier_5view": float(tm5["brier_score"]),
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote full model comparison report to %s", output_json)
    return report


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Generate unified test comparison report.")
    parser.add_argument("--baseline-dir", default="artifacts/baselines")
    parser.add_argument("--astronet-dir", default="artifacts/checkpoints/astronet")
    parser.add_argument("--astroresnet-2view-dir", default="artifacts/checkpoints/astroresnet_2view")
    parser.add_argument("--astroresnet-dir", default="artifacts/checkpoints/astroresnet")
    parser.add_argument("--output", default="artifacts/evaluation/model_comparison.json")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    bdir = Path(args.baseline_dir)
    files = {
        "dummy_stratified": bdir / "dummy_stratified_preds.npz",
        "logistic_regression_views": bdir / "logistic_regression_views_preds.npz",
        "lightgbm_physics": bdir / "lightgbm_physics_preds.npz",
        "astronet_1d": Path(args.astronet_dir) / "predictions.npz",
        "astroresnet_1d_2view": Path(args.astroresnet_2view_dir) / "predictions.npz",
        "astroresnet_1d": Path(args.astroresnet_dir) / "predictions.npz",
    }
    report = generate_comparison_report(files, Path(args.output), n_boot=args.n_boot)
    ds = report.get("dataset_summary", {})
    if ds:
        print(
            f"Test cohort: n={ds.get('n_test_tces')} TCEs ({ds.get('n_test_kepids')} stars) | "
            f"N_PC={ds.get('N_PC')}, N_AFP={ds.get('N_AFP')}, N_NTP={ds.get('N_NTP')}"
        )
    for m_name, m_data in report["models"].items():
        tm = m_data["test_metrics"]
        f1_opt = tm.get("f1_val_tuned")
        opt_str = f" | F1@thr*={f1_opt:.4f}" if f1_opt is not None else ""
        print(
            f"{m_name:28s} | PR-AUC={tm['pr_auc']:.4f} | ROC-AUC={tm['roc_auc']:.4f} "
            f"| F1@0.5={tm['f1']:.4f}{opt_str} | ECE={tm['ece']:.4f} | Brier={tm['brier_score']:.4f}"
        )
    mv = report.get("multiview_ablation_delta")
    if mv:
        print(
            f"2-view -> 5-view delta: PR-AUC={mv['pr_auc_delta']:+.4f} | "
            f"AFP rej={mv['afp_rejection_2view']:.1%} -> {mv['afp_rejection_5view']:.1%} "
            f"({mv['afp_rejection_delta']:+.1%}, {mv['afp_additional_rejected']:+d}/{mv['afp_count']} EBs)"
        )


if __name__ == "__main__":
    main()
