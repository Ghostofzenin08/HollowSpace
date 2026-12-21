"""Non-deep-learning baselines (Dummy, Logistic Regression, LightGBM on physics features).

Strictly enforces fit-on-train-only preprocessing to guarantee zero data leakage.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from exoplanet_finder.data.dataset import load_h5_split
from exoplanet_finder.data.physics_features import extract_feature_matrix
from exoplanet_finder.models.ensemble import (
    apply_temperature,
    find_optimal_f1_threshold,
    fit_platt_scaling,
)
from exoplanet_finder.utils import set_seed, setup_logging

logger = logging.getLogger(__name__)


def _concat_raw_views(data: dict[str, Any]) -> np.ndarray:
    g = np.nan_to_num(data["global_view"], nan=0.0, posinf=0.0, neginf=0.0)
    loc = np.nan_to_num(data["local_view"], nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([g, loc], axis=1)


def _extract_physics(
    data: dict[str, Any],
    physics_lookup: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list[str]]:
    if physics_lookup is not None:
        meta_cols = {"tce_id", "kepid", "label", "av_training_set", "split"}
        feat_cols = [c for c in physics_lookup.columns if c not in meta_cols]
        tce_ids = [str(x) for x in data["tce_id"]]
        if set(tce_ids).issubset(set(physics_lookup.index)):
            sub = physics_lookup.loc[tce_ids, feat_cols]
            return sub.to_numpy(dtype=np.float32), feat_cols

    df = extract_feature_matrix(
        data["global_view"],
        data["local_view"],
        odd_views=data.get("odd_view"),
        even_views=data.get("even_view"),
        secondary_views=data.get("secondary_view"),
        transit_durations_phase=(
            (data["tce_duration"] / 24.0) / np.maximum(data["tce_period"], 1e-4)
            if "tce_duration" in data and "tce_period" in data
            else None
        ),
    )
    return df.to_numpy(dtype=np.float32), list(df.columns)


def train_and_evaluate_baselines(
    h5_path: str | Path,
    output_dir: str | Path = "artifacts/baselines",
    split_col: str = "split",
    seed: int = 42,
    physics_parquet: str | Path | None = None,
    splits_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Train Dummy, Logistic Regression, and LightGBM baselines on identical splits."""
    set_seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if splits_cache is not None:
        train_data = splits_cache["train"]
        val_data = splits_cache["val"]
        test_data = splits_cache["test"]
    else:
        train_data = load_h5_split(h5_path, "train", split_col=split_col, use_multiview=True)
        val_data = load_h5_split(h5_path, "val", split_col=split_col, use_multiview=True)
        test_data = load_h5_split(h5_path, "test", split_col=split_col, use_multiview=True)

    physics_lookup: pd.DataFrame | None = None
    if physics_parquet is not None and Path(physics_parquet).exists():
        physics_lookup = pd.read_parquet(physics_parquet).drop_duplicates(subset=["tce_id"]).set_index("tce_id")

    y_train, y_val, y_test = train_data["label"], val_data["label"], test_data["label"]
    results: dict[str, dict[str, Any]] = {}

    # 1. Baseline 0: Stratified Dummy Classifier
    dummy = DummyClassifier(strategy="stratified", random_state=seed)
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    results["dummy_stratified"] = {
        "val_probs": dummy.predict_proba(np.zeros((len(y_val), 1)))[:, 1],
        "test_probs": dummy.predict_proba(np.zeros((len(y_test), 1)))[:, 1],
        "val_optimal_threshold": 0.5,
    }

    # 2. Baseline 1: Logistic Regression on raw concatenated Global + Local views
    # Mirrors Shallue & Vanderburg (2018) Linear baseline; StandardScaler fit strictly on Train.
    X_tr_raw = _concat_raw_views(train_data)
    X_va_raw = _concat_raw_views(val_data)
    X_te_raw = _concat_raw_views(test_data)

    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.05,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    logreg.fit(X_tr_raw, y_train)
    lr_val_logits = logreg.decision_function(X_va_raw)
    lr_test_logits = logreg.decision_function(X_te_raw)
    if len(np.unique(y_val)) > 1:
        lr_t, lr_b = fit_platt_scaling(lr_val_logits, y_val)
        lr_val_probs = apply_temperature(lr_val_logits, lr_t, bias=lr_b)
        lr_test_probs = apply_temperature(lr_test_logits, lr_t, bias=lr_b)
    else:
        lr_val_probs = logreg.predict_proba(X_va_raw)[:, 1]
        lr_test_probs = logreg.predict_proba(X_te_raw)[:, 1]
    results["logistic_regression_views"] = {
        "val_probs": lr_val_probs,
        "test_probs": lr_test_probs,
        "val_optimal_threshold": find_optimal_f1_threshold(lr_val_probs, y_val),
    }

    # 3. Baseline 2: LightGBM on strictly light-curve-derived physics features
    X_tr_phys, feat_names = _extract_physics(train_data, physics_lookup=physics_lookup)
    X_va_phys, _ = _extract_physics(val_data, physics_lookup=physics_lookup)
    X_te_phys, _ = _extract_physics(test_data, physics_lookup=physics_lookup)

    pos_rate = float(np.mean(y_train)) if len(y_train) else 0.5
    scale_pos_weight = (1.0 - pos_rate) / max(pos_rate, 1e-6)

    gbm = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=max(2, len(y_train) // 40),
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        verbosity=-1,
    )
    gbm.fit(
        X_tr_phys,
        y_train,
        eval_set=[(X_va_phys, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    gbm_val_logits = gbm.predict_proba(X_va_phys, raw_score=True)
    gbm_test_logits = gbm.predict_proba(X_te_phys, raw_score=True)
    if len(np.unique(y_val)) > 1:
        gbm_t, gbm_b = fit_platt_scaling(gbm_val_logits, y_val)
        gbm_val_probs = apply_temperature(gbm_val_logits, gbm_t, bias=gbm_b)
        gbm_test_probs = apply_temperature(gbm_test_logits, gbm_t, bias=gbm_b)
    else:
        gbm_val_probs = gbm.predict_proba(X_va_phys)[:, 1]
        gbm_test_probs = gbm.predict_proba(X_te_phys)[:, 1]
    results["lightgbm_physics"] = {
        "val_probs": gbm_val_probs,
        "test_probs": gbm_test_probs,
        "val_optimal_threshold": find_optimal_f1_threshold(gbm_val_probs, y_val),
    }

    # Save predictions (with full SNR/depth/period slice metadata) and LightGBM feature importances
    nan_arr = np.full(len(y_test), np.nan, dtype=np.float32)
    for name, preds in results.items():
        np.savez(
            out_path / f"{name}_preds.npz",
            val_probs=preds["val_probs"].astype(np.float32),
            val_labels=y_val.astype(np.int64),
            val_optimal_threshold=np.array([float(preds["val_optimal_threshold"])], dtype=np.float32),
            test_probs=preds["test_probs"].astype(np.float32),
            test_labels=y_test.astype(np.int64),
            test_av_class=test_data["av_training_set"],
            test_kepid=test_data["kepid"],
            test_tce_id=test_data["tce_id"],
            test_snr=test_data.get("tce_model_snr", nan_arr),
            test_depth=test_data.get("tce_depth", nan_arr),
            test_period=test_data.get("tce_period", nan_arr),
        )

    importances = dict(
        sorted(
            zip(feat_names, [int(x) for x in gbm.feature_importances_], strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    (out_path / "lightgbm_feature_importances.json").write_text(
        json.dumps(importances, indent=2), encoding="utf-8"
    )
    logger.info("Saved baseline predictions and feature importances to %s", out_path)
    return results


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Train non-DL baselines on Kepler HDF5 views.")
    parser.add_argument("--h5-path", required=True)
    parser.add_argument("--output-dir", default="artifacts/baselines")
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--physics-parquet", default=None)
    args = parser.parse_args()
    train_and_evaluate_baselines(
        h5_path=args.h5_path,
        output_dir=args.output_dir,
        split_col=args.split_col,
        seed=args.seed,
        physics_parquet=args.physics_parquet,
    )


if __name__ == "__main__":
    main()
