"""Evaluation metrics, calibration, and bootstrapped 95% confidence intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_precision(
    y_true: np.ndarray, y_prob: np.ndarray, min_precision: float = 0.90
) -> float:
    """Return maximum achievable recall where precision >= min_precision."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return 0.0
    prec, rec, _ = precision_recall_curve(y, p)
    valid = rec[prec >= min_precision]
    return float(np.max(valid)) if len(valid) else 0.0


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Compute Precision@k among top-k highest-scored candidates (ExoMiner++ ranking metric)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) == 0 or k <= 0:
        return 0.0
    k_eff = min(int(k), len(y))
    top_idx = np.argsort(-p)[:k_eff]
    return float(np.mean(y[top_idx]))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.any():
            acc_bin = float(np.mean(y[mask]))
            conf_bin = float(np.mean(p[mask]))
            ece += (float(mask.sum()) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_binary_nll(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary negative log-likelihood (log loss) with safe clipping."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if len(y) == 0:
        return 0.0
    if len(np.unique(y)) < 2:
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))
    return float(log_loss(y, p, labels=[0, 1]))


def compute_calibration_summary(
    y_true: np.ndarray,
    logits: np.ndarray,
    temperature: float,
    bias: float = 0.0,
) -> dict[str, float]:
    """Compare uncalibrated (T=1, bias=0) vs calibrated NLL, ECE, and Brier score."""
    from scipy.special import expit

    y = np.asarray(y_true, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    p_uncal = expit(z)
    p_cal = expit((z + float(bias)) / max(float(temperature), 1e-4))
    return {
        "nll_uncal": compute_binary_nll(y, p_uncal),
        "nll_cal": compute_binary_nll(y, p_cal),
        "ece_uncal": expected_calibration_error(y, p_uncal, n_bins=10),
        "ece_cal": expected_calibration_error(y, p_cal, n_bins=10),
        "brier_uncal": float(brier_score_loss(y, np.clip(p_uncal, 0.0, 1.0))),
        "brier_cal": float(brier_score_loss(y, np.clip(p_cal, 0.0, 1.0))),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    val_optimal_threshold: float | None = None,
) -> dict[str, Any]:
    """Compute full suite of imbalanced classification and calibration metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    y_pred = (p >= threshold).astype(np.int64)

    has_both = len(np.unique(y)) > 1
    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    out: dict[str, Any] = {
        "n_samples": int(len(y)),
        "positive_rate": float(np.mean(y)) if len(y) else 0.0,
        "pr_auc": float(average_precision_score(y, p)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y, p)) if has_both else 0.5,
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "recall_at_90_prec": recall_at_precision(y, p, min_precision=0.90),
        "recall_at_95_prec": recall_at_precision(y, p, min_precision=0.95),
        "precision_at_10": precision_at_k(y, p, 10),
        "precision_at_100": precision_at_k(y, p, 100),
        "brier_score": float(brier_score_loss(y, np.clip(p, 0.0, 1.0))),
        "ece": expected_calibration_error(y, p, n_bins=10),
        "nll": compute_binary_nll(y, p),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if val_optimal_threshold is not None:
        thr = float(val_optimal_threshold)
        y_pred_opt = (p >= thr).astype(np.int64)
        out["val_optimal_threshold"] = thr
        out["precision_val_tuned"] = float(precision_score(y, y_pred_opt, zero_division=0))
        out["recall_val_tuned"] = float(recall_score(y, y_pred_opt, zero_division=0))
        out["f1_val_tuned"] = float(f1_score(y, y_pred_opt, zero_division=0))
    return out


def _sample_bootstrap_indices(
    rng: np.random.Generator,
    n: int,
    cluster_indices: list[np.ndarray] | None = None,
) -> np.ndarray:
    if cluster_indices is None:
        return rng.integers(0, n, size=n)
    n_clusters = len(cluster_indices)
    chosen = rng.integers(0, n_clusters, size=n_clusters)
    return np.concatenate([cluster_indices[c] for c in chosen])


def _prepare_cluster_indices(groups: np.ndarray | None) -> list[np.ndarray] | None:
    if groups is None:
        return None
    g_arr = np.asarray(groups)
    unique_g = np.unique(g_arr)
    if len(unique_g) < 5:
        return None
    return [np.where(g_arr == u)[0] for u in unique_g]


def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    threshold: float = 0.5,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Estimate 95% percentile bootstrap CIs (star-cluster bootstrap when groups/kepid supplied)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = len(y)
    clusters = _prepare_cluster_indices(groups)

    samples: dict[str, list[float]] = {
        "pr_auc": [],
        "roc_auc": [],
        "f1": [],
        "brier_score": [],
        "ece": [],
    }
    for _ in range(n_boot):
        idx = _sample_bootstrap_indices(rng, n, clusters)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        pb = p[idx]
        samples["pr_auc"].append(float(average_precision_score(yb, pb)))
        samples["roc_auc"].append(float(roc_auc_score(yb, pb)))
        samples["f1"].append(float(f1_score(yb, (pb >= threshold).astype(np.int64), zero_division=0)))
        samples["brier_score"].append(float(brier_score_loss(yb, np.clip(pb, 0.0, 1.0))))
        samples["ece"].append(expected_calibration_error(yb, pb, n_bins=10))

    cis: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        if vals:
            arr = np.asarray(vals)
            cis[k] = {
                "mean": float(np.mean(arr)),
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
            }
        else:
            cis[k] = {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    return cis


def paired_bootstrap_pr_auc_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> dict[str, float]:
    """Paired (cluster-)bootstrap test of PR-AUC(B) - PR-AUC(A)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(prob_a, dtype=np.float64)
    pb = np.asarray(prob_b, dtype=np.float64)
    n = len(y)
    clusters = _prepare_cluster_indices(groups)

    diffs: list[float] = []
    for _ in range(n_boot):
        idx = _sample_bootstrap_indices(rng, n, clusters)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(float(average_precision_score(yb, pb[idx]) - average_precision_score(yb, pa[idx])))

    arr = np.asarray(diffs) if diffs else np.array([0.0])
    # Two-sided empirical p-value against null diff == 0
    p_val = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "mean_diff_b_minus_a": float(np.mean(arr)),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "p_value": min(1.0, p_val),
    }
