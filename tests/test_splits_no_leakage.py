"""Unit tests verifying zero kepid leakage, holdout isolation, and forbidden feature checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from exoplanet_finder.data.splits import (
    assert_no_kepid_leakage,
    create_kepid_grouped_splits,
    summarize_splits,
)
from exoplanet_finder.data.tap_catalog import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    build_tap_query,
    clean_and_audit_catalog,
)


def _make_synthetic_catalog(n_stars: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    # Include mandatory holdout stars explicitly
    star_ids = [11442793, 4852528, 11904151] + list(range(100000, 100000 + n_stars))
    classes = ["PC", "AFP", "NTP"]
    probs = [0.23, 0.61, 0.16]

    for kepid in star_ids:
        n_tces = int(rng.choice([1, 1, 2, 3]))
        for plnt in range(1, n_tces + 1):
            cls = str(rng.choice(classes, p=probs))
            rows.append(
                {
                    "kepid": kepid,
                    "tce_plnt_num": plnt,
                    "tce_period": float(rng.uniform(0.5, 100.0)),
                    "tce_time0bk": float(rng.uniform(120.0, 200.0)),
                    "tce_duration": float(rng.uniform(1.0, 10.0)),
                    "tce_depth": float(rng.uniform(100.0, 5000.0)),
                    "tce_model_snr": float(rng.uniform(7.5, 50.0)),
                    "av_training_set": cls,
                }
            )
    # Add UNK and invalid rows
    rows.append(
        {
            "kepid": 999999,
            "tce_plnt_num": 1,
            "tce_period": 10.0,
            "tce_time0bk": 130.0,
            "tce_duration": 2.0,
            "tce_depth": 300.0,
            "tce_model_snr": 10.0,
            "av_training_set": "UNK",
        }
    )
    rows.append(
        {
            "kepid": 999998,
            "tce_plnt_num": 1,
            "tce_period": -1.0,
            "tce_time0bk": 130.0,
            "tce_duration": 2.0,
            "tce_depth": 300.0,
            "tce_model_snr": 10.0,
            "av_training_set": "PC",
        }
    )
    return pd.DataFrame(rows)


def test_tap_query_blocks_forbidden_leakage_columns() -> None:
    for bad_col in ["koi_score", "av_pred_class", "av_vf_pc"]:
        with pytest.raises(ValueError, match="forbidden leakage"):
            build_tap_query("q1_q17_dr24_tce", ["kepid", bad_col])


def test_clean_and_audit_filters_invalid_and_unk() -> None:
    raw = _make_synthetic_catalog()
    labeled, unk, audit = clean_and_audit_catalog(
        raw, allowed_labels=["PC", "AFP", "NTP"], positive_classes=["PC"]
    )
    assert audit["invalid_ephemeris_rows_dropped"] == 1
    assert len(unk) == 1
    assert set(labeled["av_training_set"].unique()).issubset({"PC", "AFP", "NTP"})
    assert set(labeled["label"].unique()) == {0, 1}


def test_kepid_grouped_split_has_zero_star_leakage_and_holds_out_showcase() -> None:
    raw = _make_synthetic_catalog(n_stars=150)
    labeled, _, _ = clean_and_audit_catalog(
        raw, allowed_labels=["PC", "AFP", "NTP"], positive_classes=["PC"]
    )
    holdouts = [11442793, 4852528, 11904151]
    split_df = create_kepid_grouped_splits(
        labeled,
        n_folds=10,
        train_folds=8,
        val_folds=1,
        mandatory_holdout_kepids=holdouts,
        seed=42,
    )

    assert_no_kepid_leakage(split_df, holdouts)
    for k in holdouts:
        sub = split_df.loc[split_df["kepid"] == k]
        assert len(sub) > 0
        assert (sub["split"] == "showcase_holdout").all()

    summary = summarize_splits(split_df)
    assert summary["train"]["tce_count"] > summary["val"]["tce_count"]
    assert summary["test"]["tce_count"] > 0
    # Naive random split should demonstrate star leakage on multi-TCE stars
    assert summary["naive_random_split_leaked_stars"]["train_test_overlap_kepids"] > 0


def test_leakage_guard_catches_injected_forbidden_column() -> None:
    raw = _make_synthetic_catalog(n_stars=90)
    labeled, _, _ = clean_and_audit_catalog(
        raw, allowed_labels=["PC", "AFP", "NTP"], positive_classes=["PC"]
    )
    split_df = create_kepid_grouped_splits(labeled, mandatory_holdout_kepids=[11442793])
    bad = split_df.copy()
    bad["koi_score"] = 0.99
    with pytest.raises(AssertionError, match="Forbidden leakage"):
        assert_no_kepid_leakage(bad, [11442793])
    assert "koi_score" in FORBIDDEN_LEAKAGE_COLUMNS


def test_sample_stratified_stars_full_and_subset_prevalence() -> None:
    from exoplanet_finder.data.mast_stream import sample_stratified_stars

    raw = _make_synthetic_catalog(n_stars=150)
    labeled, _, _ = clean_and_audit_catalog(
        raw, allowed_labels=["PC", "AFP", "NTP"], positive_classes=["PC"]
    )
    split_df = create_kepid_grouped_splits(labeled, mandatory_holdout_kepids=[11442793])

    full_df = sample_stratified_stars(split_df, max_tces=0, max_period_days=None, include_showcase_holdout=True)
    assert len(full_df) == len(split_df)

    filtered_full = sample_stratified_stars(split_df, max_tces=0, max_period_days=50.0, include_showcase_holdout=True)
    assert len(filtered_full) < len(split_df)
    assert (filtered_full["tce_period"] <= 50.0).all()

    sub_df = sample_stratified_stars(split_df, max_tces=80, seed=42)
    assert_no_kepid_leakage(sub_df, [11442793])
    # Subset positive rate stays close to true catalog prevalence (~0.23) instead of hardcoded 0.40
    assert 0.10 <= float(sub_df["label"].mean()) <= 0.36
