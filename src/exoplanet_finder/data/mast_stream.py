"""Fast NASA Kepler light-curve streamer (direct STScI HTTPS + Lightkurve fallback).

Streams Kepler Q0-Q17 long-cadence PDCSAP_FLUX light curves in memory directly from
NASA/STScI's public archive (`archive.stsci.edu/pub/kepler/lightcurves/`), applying
Kepler's default quality bitmask (1130799) and per-quarter median stitching without
writing 90 GB of raw FITS files to disk. Falls back to `lightkurve` when requested.
"""

from __future__ import annotations

import argparse
import io
import logging
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from tqdm import tqdm

from exoplanet_finder.data.preprocessing import LightCurveViews, generate_views
from exoplanet_finder.utils import get_project_root, load_yaml, setup_logging

logger = logging.getLogger(__name__)

# Official Kepler "default" quality bitmask (matches lightkurve.read_kepler_lightcurve)
KEPLER_DEFAULT_QUALITY_BITMASK = 1130799
STSCI_BASE_URL = "https://archive.stsci.edu/pub/kepler/lightcurves"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (ExoplanetFinder/0.1; NASA Kepler Research)"}
_LIGHTKURVE_LOCK = threading.Lock()


def fetch_kepler_light_curve_stsci(
    kepid: int,
    flux_column: str = "PDCSAP_FLUX",
    max_quarters: int | None = None,
    timeout: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream and stitch Kepler long-cadence FITS directly in memory from STScI HTTPS."""
    kic9 = f"{int(kepid):09d}"
    kic4 = kic9[:4]
    dir_url = f"{STSCI_BASE_URL}/{kic4}/{kic9}/"

    session = requests.Session()
    session.headers.update(HTTP_HEADERS)

    resp = session.get(dir_url, timeout=timeout)
    resp.raise_for_status()
    fits_files = sorted(set(re.findall(r"kplr\d+-\d+_llc\.fits", resp.text)))
    if not fits_files:
        raise ValueError(f"No long-cadence FITS files listed at {dir_url}")

    if max_quarters is not None and len(fits_files) > max_quarters:
        fits_files = fits_files[:max_quarters]

    col_upper = flux_column.upper()
    time_parts: list[np.ndarray] = []
    flux_parts: list[np.ndarray] = []

    for fname in fits_files:
        f_resp = session.get(f"{dir_url}{fname}", timeout=timeout)
        f_resp.raise_for_status()
        with fits.open(io.BytesIO(f_resp.content), memmap=False) as hdul:
            data = hdul["LIGHTCURVE"].data
            t = np.asarray(data["TIME"], dtype=np.float64)
            f = np.asarray(data[col_upper], dtype=np.float64)
            q = np.asarray(data["SAP_QUALITY"], dtype=np.int64)

        valid = np.isfinite(t) & np.isfinite(f) & ((q & KEPLER_DEFAULT_QUALITY_BITMASK) == 0)
        t_v, f_v = t[valid], f[valid]
        if len(t_v) < 10:
            continue
        med = float(np.median(f_v))
        if med <= 0.0:
            continue
        # Per-quarter median normalization (mirrors LightCurveCollection.stitch())
        time_parts.append(t_v)
        flux_parts.append(f_v / med)

    if not time_parts:
        raise ValueError(f"No valid PDCSAP cadences for KIC {kepid}")

    all_t = np.concatenate(time_parts)
    all_f = np.concatenate(flux_parts)
    order = np.argsort(all_t)
    return all_t[order], all_f[order]


def fetch_kepler_light_curve(
    kepid: int,
    download_dir: Path | None = None,
    flux_column: str = "pdcsap_flux",
    quality_bitmask: str = "default",
    max_quarters: int | None = None,
    prefer_stsci_direct: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Download and stitch Kepler long-cadence light curves (STScI direct -> Lightkurve fallback)."""
    if prefer_stsci_direct:
        for attempt in range(2):
            try:
                return fetch_kepler_light_curve_stsci(
                    kepid=kepid,
                    flux_column=flux_column,
                    max_quarters=max_quarters,
                )
            except Exception as exc:
                if attempt == 0:
                    time.sleep(0.5)
                else:
                    logger.debug(
                        "STScI direct failed for KIC %s (%s); falling back to Lightkurve.",
                        kepid,
                        exc,
                    )

    import lightkurve as lk

    with _LIGHTKURVE_LOCK:
        target = f"KIC {int(kepid)}"
        search = lk.search_lightcurve(target, author="Kepler", exptime=1800)
        if len(search) == 0:
            search = lk.search_lightcurve(target, mission="Kepler")
        if len(search) == 0:
            raise ValueError(f"No Kepler light curves found on MAST for {target}.")

        if max_quarters is not None and len(search) > max_quarters:
            search = search[:max_quarters]

        dl_str = str(download_dir) if download_dir is not None else None
        lcc = search.download_all(
            download_dir=dl_str,
            quality_bitmask=quality_bitmask,
            flux_column=flux_column,
        )
        if lcc is None or len(lcc) == 0:
            raise ValueError(f"Failed to download light curves for {target}.")

        stitched = lcc.stitch()
        time_vals = np.asarray(stitched.time.value, dtype=np.float64)
        flux_vals = np.asarray(stitched.flux.value, dtype=np.float64)
        return time_vals, flux_vals


def _cleanup_star_fits(cache_dir: Path, kepid: int) -> None:
    """Remove any fallback Lightkurve raw FITS files for a processed KIC target."""
    if not cache_dir.exists():
        return
    kic_padded = f"{int(kepid):09d}"
    for p in cache_dir.rglob(f"*{kic_padded}*"):
        try:
            if p.is_file():
                p.unlink(missing_ok=True)
            elif p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def process_single_star_tces(
    kepid: int,
    tce_rows: pd.DataFrame,
    preproc_cfg: dict[str, Any],
    cache_dir: Path,
    cleanup_fits: bool = True,
    max_quarters: int | None = None,
) -> list[tuple[dict[str, Any], LightCurveViews]]:
    """Fetch one star's Kepler FITS once, generate multi-view tensors for all its TCEs."""
    time_vals, flux_vals = fetch_kepler_light_curve(
        kepid=kepid,
        download_dir=cache_dir,
        flux_column=preproc_cfg.get("flux_column", "pdcsap_flux"),
        quality_bitmask=preproc_cfg.get("quality_bitmask", "default"),
        max_quarters=max_quarters,
        prefer_stsci_direct=True,
    )
    results: list[tuple[dict[str, Any], LightCurveViews]] = []
    try:
        for _, row in tce_rows.iterrows():
            views = generate_views(
                time=time_vals,
                flux=flux_vals,
                period=float(row["tce_period"]),
                t0=float(row["tce_time0bk"]),
                duration_hours=float(row["tce_duration"]),
                detrend=True,
                detrend_method=preproc_cfg.get("detrend_method", "biweight"),
                global_num_bins=int(preproc_cfg.get("global_num_bins", 2001)),
                local_num_bins=int(preproc_cfg.get("local_num_bins", 201)),
                local_half_width_durations=float(preproc_cfg.get("local_half_width_durations", 4.0)),
                local_bin_width_durations=float(preproc_cfg.get("local_bin_width_durations", 0.16)),
                outlier_sigma_upper=float(preproc_cfg.get("outlier_sigma_upper", 4.0)),
                outlier_sigma_lower=(
                    float(preproc_cfg["outlier_sigma_lower"])
                    if preproc_cfg.get("outlier_sigma_lower") is not None
                    else None
                ),
                gap_width=float(preproc_cfg.get("gap_width_days", 0.75)),
                norm_eps=float(preproc_cfg.get("norm_eps", 1e-8)),
            )
            results.append((row.to_dict(), views))
    finally:
        if cleanup_fits:
            _cleanup_star_fits(cache_dir, kepid)
    return results


def sample_stratified_stars(
    splits_df: pd.DataFrame,
    max_tces: int,
    seed: int = 42,
    max_period_days: float | None = None,
) -> pd.DataFrame:
    """Select a stratified, kepid-intact subset preserving train/val/test and PC/AFP/NTP ratios."""
    if max_tces <= 0 or max_tces >= len(splits_df):
        return splits_df.copy()

    rng = np.random.default_rng(seed)
    pool = splits_df.loc[splits_df["split"].isin(["train", "val", "test"])].copy()
    if max_period_days is not None:
        pool = pool.loc[pool["tce_period"] <= max_period_days].copy()
    selected_kepids: list[int] = []

    for split_name, frac in [("train", 0.74), ("val", 0.13), ("test", 0.13)]:
        target_n = max(12, int(round(max_tces * frac)))
        sub = pool.loc[pool["split"] == split_name]
        star_cls = sub.groupby("kepid")["av_training_set"].first()
        per_class_quota = {
            "PC": max(4, int(round(target_n * 0.40))),
            "AFP": max(4, int(round(target_n * 0.42))),
            "NTP": max(2, int(round(target_n * 0.18))),
        }
        for cls_name, quota in per_class_quota.items():
            candidates = star_cls.index[star_cls == cls_name].to_numpy()
            rng.shuffle(candidates)
            count = 0
            for k in candidates:
                selected_kepids.append(int(k))
                count += int((sub["kepid"] == k).sum())
                if count >= quota:
                    break

    return pool.loc[pool["kepid"].isin(set(selected_kepids))].reset_index(drop=True)


def _record_from_views(row: dict[str, Any], views: LightCurveViews) -> dict[str, Any]:
    return {
        "tce_id": str(row["tce_id"]),
        "kepid": int(row["kepid"]),
        "label": int(row["label"]),
        "av_training_set": str(row["av_training_set"]),
        "split": str(row["split"]),
        "random_tce_split": str(row["random_tce_split"]),
        "tce_period": float(row["tce_period"]),
        "tce_duration": float(row["tce_duration"]),
        "tce_depth": float(row["tce_depth"]) if pd.notna(row["tce_depth"]) else np.nan,
        "tce_model_snr": float(row["tce_model_snr"]) if pd.notna(row["tce_model_snr"]) else np.nan,
        "global_view": views.global_view,
        "local_view": views.local_view,
        "odd_view": views.odd_view,
        "even_view": views.even_view,
        "secondary_view": views.secondary_view,
    }


def build_multiview_hdf5_from_mast(
    config_path: str | Path = "configs/data.yaml",
    output_h5: Path | None = None,
    max_tces: int = 260,
    max_quarters: int | None = 6,
    workers: int = 6,
    cleanup_fits: bool = True,
) -> dict[str, int]:
    """Stream real Kepler FITS in parallel into a resumable multi-view HDF5 dataset."""
    cfg = load_yaml(config_path)
    root = get_project_root()
    splits_df = pd.read_parquet(root / cfg["paths"]["catalog_splits"])
    max_period = float(max_quarters * 20.0) if max_quarters is not None else None
    target_df = sample_stratified_stars(
        splits_df, max_tces=max_tces, seed=cfg["seed"], max_period_days=max_period
    )

    out_path = output_h5 or (root / cfg["paths"]["multiview_h5"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = root / cfg["paths"]["fits_cache"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        with h5py.File(out_path, "r") as hf:
            for i in range(len(hf["tce_id"])):
                tid = hf["tce_id"][i].decode("utf-8") if isinstance(hf["tce_id"][i], bytes) else str(hf["tce_id"][i])
                existing[tid] = {
                    "tce_id": tid,
                    "kepid": int(hf["kepid"][i]),
                    "label": int(hf["label"][i]),
                    "av_training_set": hf["av_training_set"][i].decode("utf-8")
                    if isinstance(hf["av_training_set"][i], bytes)
                    else str(hf["av_training_set"][i]),
                    "split": hf["split"][i].decode("utf-8")
                    if isinstance(hf["split"][i], bytes)
                    else str(hf["split"][i]),
                    "random_tce_split": hf["random_tce_split"][i].decode("utf-8")
                    if isinstance(hf["random_tce_split"][i], bytes)
                    else str(hf["random_tce_split"][i]),
                    "tce_period": float(hf["tce_period"][i]),
                    "tce_duration": float(hf["tce_duration"][i]),
                    "tce_depth": float(hf["tce_depth"][i]),
                    "tce_model_snr": float(hf["tce_model_snr"][i]),
                    "global_view": hf["global_view"][i],
                    "local_view": hf["local_view"][i],
                    "odd_view": hf["odd_view"][i],
                    "even_view": hf["even_view"][i],
                    "secondary_view": hf["secondary_view"][i],
                }

    records = list(existing.values())
    failed = 0
    pending_groups: list[tuple[int, pd.DataFrame]] = []
    for kepid, group in target_df.groupby("kepid"):
        pending = group.loc[~group["tce_id"].isin(existing)]
        if len(pending) > 0:
            pending_groups.append((int(kepid), pending.copy()))

    logger.info(
        "Streaming %d pending Kepler stars (%d target TCEs) with %d workers (max_quarters=%s)...",
        len(pending_groups),
        sum(len(g) for _, g in pending_groups),
        workers,
        max_quarters,
    )

    completed_stars = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(
                process_single_star_tces,
                kepid,
                pending,
                cfg["preprocessing"],
                cache_dir,
                cleanup_fits,
                max_quarters,
            ): (kepid, len(pending))
            for kepid, pending in pending_groups
        }
        for fut in tqdm(as_completed(future_map), total=len(future_map), desc="Streaming Kepler STScI"):
            kepid, n_tces = future_map[fut]
            try:
                processed = fut.result()
                for row_dict, views in processed:
                    rec = _record_from_views(row_dict, views)
                    records.append(rec)
                    existing[rec["tce_id"]] = rec
            except Exception as exc:
                failed += n_tces
                logger.warning("Skipping KIC %s (%d TCEs): %s", kepid, n_tces, exc)

            completed_stars += 1
            if completed_stars % 40 == 0 and records:
                _write_multiview_h5(out_path, records)

    if not records:
        raise RuntimeError("No Kepler light curves were successfully processed.")

    _write_multiview_h5(out_path, records)
    stats = {
        "processed_tces": len(records),
        "failed_tces": failed,
        "unique_stars": len({r["kepid"] for r in records}),
    }
    logger.info("Saved multi-view HDF5 dataset to %s: %s", out_path, stats)
    return stats


def _write_multiview_h5(out_path: Path, records: list[dict[str, Any]]) -> None:
    str_dt = h5py.string_dtype(encoding="utf-8")
    tmp_path = out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp_path, "w") as hf:
        hf.create_dataset("tce_id", data=np.asarray([r["tce_id"] for r in records], dtype=object), dtype=str_dt)
        hf.create_dataset("kepid", data=np.asarray([r["kepid"] for r in records], dtype=np.int64))
        hf.create_dataset("label", data=np.asarray([r["label"] for r in records], dtype=np.int64))
        hf.create_dataset(
            "av_training_set", data=np.asarray([r["av_training_set"] for r in records], dtype=object), dtype=str_dt
        )
        hf.create_dataset("split", data=np.asarray([r["split"] for r in records], dtype=object), dtype=str_dt)
        hf.create_dataset(
            "random_tce_split",
            data=np.asarray([r["random_tce_split"] for r in records], dtype=object),
            dtype=str_dt,
        )
        hf.create_dataset("tce_period", data=np.asarray([r["tce_period"] for r in records], dtype=np.float32))
        hf.create_dataset("tce_duration", data=np.asarray([r["tce_duration"] for r in records], dtype=np.float32))
        hf.create_dataset("tce_depth", data=np.asarray([r["tce_depth"] for r in records], dtype=np.float32))
        hf.create_dataset("tce_model_snr", data=np.asarray([r["tce_model_snr"] for r in records], dtype=np.float32))
        for key in ["global_view", "local_view", "odd_view", "even_view", "secondary_view"]:
            hf.create_dataset(
                key,
                data=np.stack([np.asarray(r[key], dtype=np.float32) for r in records]),
                compression="gzip",
                compression_opts=4,
            )
        hf.attrs["has_multiview"] = True
    tmp_path.replace(out_path)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Stream real NASA Kepler light curves into multi-view HDF5.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--max-tces", type=int, default=260)
    parser.add_argument("--max-quarters", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--keep-fits", action="store_true")
    args = parser.parse_args()
    stats = build_multiview_hdf5_from_mast(
        config_path=args.config,
        max_tces=args.max_tces,
        max_quarters=args.max_quarters,
        workers=args.workers,
        cleanup_fits=not args.keep_fits,
    )
    print(stats)


if __name__ == "__main__":
    main()
