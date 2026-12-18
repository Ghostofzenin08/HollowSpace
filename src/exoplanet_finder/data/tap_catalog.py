"""NASA Exoplanet Archive TAP API fetcher for Kepler Q1-Q17 DR24 TCE catalog."""

from __future__ import annotations

import argparse
import io
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests

from exoplanet_finder.utils import get_project_root, load_yaml, setup_logging

logger = logging.getLogger(__name__)

# Columns that encode NASA pipeline vetting scores or final dispositions —
# strictly forbidden as model input features to prevent target leakage.
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "av_pred_class",
        "av_vf_pc",
        "av_vf_afp",
        "av_vf_ntp",
        "av_vf_pc_err",
        "av_vf_afp_err",
        "av_vf_ntp_err",
        "koi_score",
        "koi_disposition",
        "koi_pdisposition",
        "koi_fpflag_nt",
        "koi_fpflag_ss",
        "koi_fpflag_co",
        "koi_fpflag_ec",
        "tce_rogue_flag",
    }
)


def build_tap_query(table: str, columns: list[str]) -> str:
    """Construct a clean ADQL SELECT query after checking for forbidden columns."""
    leaked = FORBIDDEN_LEAKAGE_COLUMNS.intersection(columns)
    if leaked:
        raise ValueError(f"Refusing to query forbidden leakage columns: {sorted(leaked)}")
    col_str = ", ".join(columns)
    return f"SELECT {col_str} FROM {table}"


def download_dr24_tce_csv(endpoint: str, query: str, timeout: int = 120) -> pd.DataFrame:
    """Fetch Kepler DR24 TCE table via NASA Exoplanet Archive synchronous TAP."""
    url = f"{endpoint}?query={quote_plus(query)}&format=csv"
    logger.info("Querying NASA Exoplanet Archive TAP: %s", endpoint)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    logger.info("Downloaded %d rows and %d columns from NASA TAP.", len(df), df.shape[1])
    return df


def clean_and_audit_catalog(
    df: pd.DataFrame,
    allowed_labels: list[str],
    positive_classes: list[str],
    unlabeled_class: str = "UNK",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate DR24 schema, audit anomalies/missingness, and map binary labels.

    Returns:
        labeled_df: Valid rows with av_training_set in allowed_labels (PC/AFP/NTP).
        unk_df: Valid rows with av_training_set == UNK for optional candidate ranking.
        audit: Structured summary dictionary for EDA and verification.
    """
    audit: dict[str, Any] = {
        "raw_row_count": int(len(df)),
        "missing_counts": {k: int(v) for k, v in df.isna().sum().items()},
        "raw_label_counts": {
            str(k): int(v) for k, v in df["av_training_set"].value_counts(dropna=False).items()
        },
    }

    work = df.copy()
    # Normalize string labels
    work["av_training_set"] = work["av_training_set"].astype(str).str.strip()

    # Check required physical ephemeris columns
    required_cols = ["kepid", "tce_plnt_num", "tce_period", "tce_time0bk", "tce_duration"]
    invalid_mask = (
        work[required_cols].isna().any(axis=1)
        | (work["tce_period"] <= 0)
        | (work["tce_duration"] <= 0)
    )
    audit["invalid_ephemeris_rows_dropped"] = int(invalid_mask.sum())
    work = work.loc[~invalid_mask].copy()

    work["kepid"] = work["kepid"].astype(np.int64)
    work["tce_plnt_num"] = work["tce_plnt_num"].astype(np.int32)
    work["tce_id"] = [
        f"{k}_{p:02d}"
        for k, p in zip(work["kepid"].to_numpy(), work["tce_plnt_num"].to_numpy(), strict=True)
    ]

    # Deduplicate on composite primary key (kepid, tce_plnt_num) if any exist
    dup_count = int(work.duplicated(subset=["tce_id"]).sum())
    audit["duplicate_tce_ids_dropped"] = dup_count
    if dup_count > 0:
        work = work.drop_duplicates(subset=["tce_id"], keep="first").copy()

    unk_df = work.loc[work["av_training_set"] == unlabeled_class].copy().reset_index(drop=True)
    labeled_df = work.loc[work["av_training_set"].isin(allowed_labels)].copy().reset_index(drop=True)
    labeled_df["label"] = labeled_df["av_training_set"].isin(positive_classes).astype(np.int64)

    audit["labeled_row_count"] = int(len(labeled_df))
    audit["unk_row_count"] = int(len(unk_df))
    audit["unique_labeled_kepids"] = int(labeled_df["kepid"].nunique())
    audit["multi_tce_stars"] = int((labeled_df.groupby("kepid").size() > 1).sum())
    audit["positive_count"] = int((labeled_df["label"] == 1).sum())
    audit["negative_count"] = int((labeled_df["label"] == 0).sum())
    audit["positive_rate"] = float(labeled_df["label"].mean()) if len(labeled_df) else 0.0

    return labeled_df, unk_df, audit


def fetch_and_save_catalog(config_path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Download, validate, and persist NASA DR24 TCE catalog tables."""
    cfg = load_yaml(config_path)
    root = get_project_root()

    tap_cfg = cfg["nasa_tap"]
    label_cfg = cfg["labels"]
    paths_cfg = cfg["paths"]

    query = build_tap_query(tap_cfg["table"], tap_cfg["columns"])
    raw_df = download_dr24_tce_csv(tap_cfg["endpoint"], query)

    raw_path = root / paths_cfg["catalog_raw"]
    unk_path = root / paths_cfg["unk_candidates"]
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    labeled_df, unk_df, audit = clean_and_audit_catalog(
        raw_df,
        allowed_labels=label_cfg["allowed_training"],
        positive_classes=label_cfg["positive_classes"],
        unlabeled_class=label_cfg["unlabeled_class"],
    )

    labeled_df.to_parquet(raw_path, index=False)
    unk_df.to_parquet(unk_path, index=False)

    audit_path = raw_path.parent / "dr24_catalog_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info(
        "Saved %d labeled TCEs (%d unique stars, %.2f%% PC) to %s",
        len(labeled_df),
        audit["unique_labeled_kepids"],
        100.0 * audit["positive_rate"],
        raw_path,
    )
    return audit


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Fetch NASA Kepler DR24 TCE catalog via TAP.")
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data YAML config.")
    args = parser.parse_args()
    audit = fetch_and_save_catalog(args.config)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
