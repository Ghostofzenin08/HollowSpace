"""Leakage-free kepid-grouped stratified splitting for Kepler DR24 TCEs."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from exoplanet_finder.data.tap_catalog import FORBIDDEN_LEAKAGE_COLUMNS
from exoplanet_finder.utils import get_project_root, load_yaml, setup_logging

logger = logging.getLogger(__name__)


def assert_no_kepid_leakage(
    df: pd.DataFrame,
    mandatory_holdout_kepids: list[int] | set[int],
    split_col: str = "split",
) -> None:
    """Strictly verify zero star-level (kepid) overlap across splits and holdouts."""
    leaked_cols = FORBIDDEN_LEAKAGE_COLUMNS.intersection(df.columns)
    if leaked_cols:
        raise AssertionError(f"Forbidden leakage columns present in split table: {sorted(leaked_cols)}")

    train_k = set(df.loc[df[split_col] == "train", "kepid"].unique())
    val_k = set(df.loc[df[split_col] == "val", "kepid"].unique())
    test_k = set(df.loc[df[split_col] == "test", "kepid"].unique())
    holdout_set = {int(k) for k in mandatory_holdout_kepids}

    if train_k & val_k:
        raise AssertionError(f"kepid leakage between train and val: {len(train_k & val_k)} stars")
    if train_k & test_k:
        raise AssertionError(f"kepid leakage between train and test: {len(train_k & test_k)} stars")
    if val_k & test_k:
        raise AssertionError(f"kepid leakage between val and test: {len(val_k & test_k)} stars")
    if train_k & holdout_set:
        raise AssertionError(f"Mandatory holdout star leaked into train: {train_k & holdout_set}")
    if val_k & holdout_set:
        raise AssertionError(f"Mandatory holdout star leaked into val: {val_k & holdout_set}")


def create_kepid_grouped_splits(
    df: pd.DataFrame,
    n_folds: int = 10,
    train_folds: int = 8,
    val_folds: int = 1,
    mandatory_holdout_kepids: list[int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign kepid-grouped stratified train/val/test splits plus random ablation split.

    All TCEs belonging to the same star (kepid) are guaranteed to reside in a
    single split. Stratification uses the 3-class `av_training_set` (PC/AFP/NTP)
    so both Astrophysical False Positives (eclipsing binaries) and Non-Transiting
    Phenomena remain balanced across splits.
    """
    holdout_ids = set(int(k) for k in (mandatory_holdout_kepids or []))
    out = df.copy().reset_index(drop=True)
    out["split"] = ""
    out["fold"] = -1

    holdout_mask = out["kepid"].isin(holdout_ids)
    out.loc[holdout_mask, "split"] = "showcase_holdout"

    pool_idx = out.index[~holdout_mask].to_numpy()
    pool = out.loc[pool_idx]

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    strat_target = pool["av_training_set"].astype(str)
    groups = pool["kepid"].to_numpy()

    for fold_id, (_, val_rel_idx) in enumerate(sgkf.split(pool, strat_target, groups)):
        abs_idx = pool_idx[val_rel_idx]
        out.loc[abs_idx, "fold"] = fold_id
        if fold_id < train_folds:
            out.loc[abs_idx, "split"] = "train"
        elif fold_id < train_folds + val_folds:
            out.loc[abs_idx, "split"] = "val"
        else:
            out.loc[abs_idx, "split"] = "test"

    # Secondary naive TCE-row random split (matching original AstroNet script)
    # kept strictly for Phase 5 leakage ablation reporting.
    out["random_tce_split"] = "showcase_holdout"
    if len(pool_idx) >= 10:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        train_rel, temp_rel = next(sss1.split(pool, strat_target))
        temp_abs = pool_idx[temp_rel]
        out.loc[pool_idx[train_rel], "random_tce_split"] = "train"

        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        val_rel2, test_rel2 = next(sss2.split(out.loc[temp_abs], out.loc[temp_abs, "av_training_set"]))
        out.loc[temp_abs[val_rel2], "random_tce_split"] = "val"
        out.loc[temp_abs[test_rel2], "random_tce_split"] = "test"

    assert_no_kepid_leakage(out, holdout_ids, split_col="split")
    return out


def summarize_splits(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-split row counts, unique star counts, and class balance."""
    summary: dict[str, Any] = {}
    for split_name in ["train", "val", "test", "showcase_holdout"]:
        sub = df.loc[df["split"] == split_name]
        summary[split_name] = {
            "tce_count": int(len(sub)),
            "unique_kepids": int(sub["kepid"].nunique()),
            "class_counts": {str(k): int(v) for k, v in sub["av_training_set"].value_counts().items()},
            "positive_rate": float(sub["label"].mean()) if len(sub) else 0.0,
        }

    # Quantify how many stars would have leaked under naive random TCE splitting
    rand_train_k = set(df.loc[df["random_tce_split"] == "train", "kepid"].unique())
    rand_val_k = set(df.loc[df["random_tce_split"] == "val", "kepid"].unique())
    rand_test_k = set(df.loc[df["random_tce_split"] == "test", "kepid"].unique())
    summary["naive_random_split_leaked_stars"] = {
        "train_test_overlap_kepids": int(len(rand_train_k & rand_test_k)),
        "train_val_overlap_kepids": int(len(rand_train_k & rand_val_k)),
    }
    return summary


def build_and_save_splits(config_path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Load raw labeled DR24 catalog, apply kepid-grouped splits, and persist."""
    cfg = load_yaml(config_path)
    root = get_project_root()

    raw_path = root / cfg["paths"]["catalog_raw"]
    out_path = root / cfg["paths"]["catalog_splits"]
    df = pd.read_parquet(raw_path)

    split_cfg = cfg["splits"]
    split_df = create_kepid_grouped_splits(
        df,
        n_folds=split_cfg["n_folds"],
        train_folds=split_cfg["train_folds"],
        val_folds=split_cfg["val_folds"],
        mandatory_holdout_kepids=split_cfg["mandatory_holdout_kepids"],
        seed=cfg["seed"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_parquet(out_path, index=False)

    summary = summarize_splits(split_df)
    (out_path.parent / "dr24_splits_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Saved leakage-free kepid-grouped splits to %s", out_path)
    return summary


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Create kepid-grouped DR24 train/val/test splits.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    summary = build_and_save_splits(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
