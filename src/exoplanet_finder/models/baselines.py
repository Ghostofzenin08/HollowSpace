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
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from exoplanet_finder.data.dataset import load_h5_split
from exoplanet_finder.data.physics_features import extract_feature_matrix
from exoplanet_finder.utils import set_seed, setup_logging

logger = logging.getLogger(__name__)


def _concat_raw_views(data: dict[str, Any]) -> np.ndarray:
    g = np.nan_to_num(data["global_view"], nan=0.0, posinf=0.0, neginf=0.0)
    loc = np.nan_to_num(data["local_view"], nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([g, loc], axis=1)


def _extract_physics(data: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    df = extract_feature_matrix(
        data["global_view"],
        data["local_view"],
        odd_views=data.get("odd_view"),
        even_views=data.get("even_view"),
        secondary_views=data.get("secondary_view"),
    )
    return df.to_numpy(dtype=np.float32), list(df.columns)


def train_and_evaluate_baselines(
    h5_path: str | Path,
    output_dir: str | Path = "artifacts/baselines",
    split_col: str = "split",
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Train Dummy, Logistic Regression, and LightGBM baselines on identical splits."""
    set_seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_data = load_h5_split(h5_path, "train", split_col=split_col, use_multiview=True)
    val_data = load_h5_split(h5_path, "val", split_col=split_col, use_multiview=True)
    test_data = load_h5_split(h5_path, "test", split_col=split_col, use_multiview=True)

    y_train, y_val, y_test = train_data["label"], val_data["label"], test_data["label"]
    results: dict[str, dict[str, np.ndarray]] = {}

    # 1. Baseline 0: Stratified Dummy Classifier
    dummy = DummyClassifier(strategy="stratified", random_state=seed)
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    results["dummy_stratified"] = {
        "val_probs": dummy.predict_proba(np.zeros((len(y_val), 1)))[:, 1],
        "test_probs": dummy.predict_proba(np.zeros((len(y_test), 1)))[:, 1],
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
    results["logistic_regression_views"] = {
        "val_probs": logreg.predict_proba(X_va_raw)[:, 1],
        "test_probs": logreg.predict_proba(X_te_raw)[:, 1],
    }

    # 3. Baseline 2: LightGBM on strictly light-curve-derived physics features
    X_tr_phys, feat_names = _extract_physics(train_data)
    X_va_phys, _ = _extract_physics(val_data)
    X_te_phys, _ = _extract_physics(test_data)

    pos_rate = float(np.mean(y_train)) if len(y_train) else 0.5
    scale_pos_weight = (1.0 - pos_rate) / max(pos_rate, 1e-6)

    gbm = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=max(5, len(y_train) // 40),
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
    results["lightgbm_physics"] = {
        "val_probs": gbm.predict_proba(X_va_phys)[:, 1],
        "test_probs": gbm.predict_proba(X_te_phys)[:, 1],
    }

    # Save predictions and LightGBM feature importances
    for name, preds in results.items():
        np.savez(
            out_path / f"{name}_preds.npz",
            val_probs=preds["val_probs"].astype(np.float32),
            val_labels=y_val.astype(np.int64),
            test_probs=preds["test_probs"].astype(np.float32),
            test_labels=y_test.astype(np.int64),
            test_av_class=test_data["av_training_set"],
            test_kepid=test_data["kepid"],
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
    args = parser.parse_args()
    train_and_evaluate_baselines(
        h5_path=args.h5_path,
        output_dir=args.output_dir,
        split_col=args.split_col,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
