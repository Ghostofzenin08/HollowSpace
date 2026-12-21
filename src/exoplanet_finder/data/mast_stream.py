"""Fast NASA Kepler light-curve streamer (AWS Open Data S3 + STScI HTTPS fallback).

Streams Kepler Q0-Q17 long-cadence PDCSAP_FLUX light curves directly in memory from
NASA/STScI's public AWS Open Data bucket (`s3://stpubdata`, anonymous HTTPS) with
direct `archive.stsci.edu/pub/kepler/lightcurves/` fallback, applying Kepler's default
quality bitmask (1130799) and per-quarter median stitching without persisting raw FITS
files to disk. Deduplicates downloads by `kepid` before extracting per-TCE views.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
import re
import shutil
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from exoplanet_finder.data.physics_features import extract_feature_matrix
from exoplanet_finder.data.preprocessing import (
    LightCurveViews,
    generate_views,
    remove_asymmetric_outliers,
    remove_non_finite,
)
from exoplanet_finder.utils import get_project_root, load_yaml, setup_logging

logger = logging.getLogger(__name__)

# Official Kepler "default" quality bitmask (matches lightkurve.read_kepler_lightcurve)
KEPLER_DEFAULT_QUALITY_BITMASK = 1130799
S3_STPUBDATA_URL = "https://stpubdata.s3.amazonaws.com"
STSCI_BASE_URL = "https://archive.stsci.edu/pub/kepler/lightcurves"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (ExoplanetFinder/0.2; NASA Kepler Research)"}
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
MAX_CONCURRENT_WORKERS = 30

_LIGHTKURVE_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()


def _get_thread_session(pool_size: int = 32) -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(HTTP_HEADERS)
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _http_get_with_retries(
    url: str,
    session: requests.Session | None = None,
    timeout: int = 25,
    max_retries: int = 4,
    backoff_base: float = 0.6,
) -> requests.Response:
    sess = session or _get_thread_session()
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code in RETRYABLE_HTTP_CODES:
                raise requests.HTTPError(f"HTTP {resp.status_code} for {url}", response=resp)
            resp.raise_for_status()
            return resp
        except requests.HTTPError as exc:
            last_exc = exc
            code = exc.response.status_code if exc.response is not None else None
            if code is not None and code not in RETRYABLE_HTTP_CODES:
                raise
        except requests.RequestException as exc:
            last_exc = exc

        if attempt < max_retries - 1:
            delay = backoff_base * (2**attempt) + random.uniform(0.0, 0.35)
            logger.warning(
                "Retry %d/%d for %s (%s); sleeping %.2fs",
                attempt + 1,
                max_retries,
                url,
                last_exc,
                delay,
            )
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc


def _parse_kepler_fits_bytes(
    raw_bytes: bytes,
    col_upper: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Decode one Kepler FITS quarter in memory and return median-normalized (time, flux)."""
    with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
        data = hdul["LIGHTCURVE"].data
        t = np.asarray(data["TIME"], dtype=np.float64)
        f = np.asarray(data[col_upper], dtype=np.float64)
        q = np.asarray(data["SAP_QUALITY"], dtype=np.int64)

    valid = np.isfinite(t) & np.isfinite(f) & ((q & KEPLER_DEFAULT_QUALITY_BITMASK) == 0)
    t_v, f_v = t[valid], f[valid]
    if len(t_v) < 10:
        return None
    med = float(np.median(f_v))
    if med <= 0.0:
        return None
    return t_v, f_v / med


def _stitch_quarter_parts(
    time_parts: list[np.ndarray],
    flux_parts: list[np.ndarray],
    kepid: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not time_parts:
        raise ValueError(f"No valid PDCSAP cadences for KIC {kepid}")
    all_t = np.concatenate(time_parts)
    all_f = np.concatenate(flux_parts)
    order = np.argsort(all_t)
    return all_t[order], all_f[order]


def list_kepler_fits_s3(
    kepid: int,
    session: requests.Session | None = None,
    timeout: int = 25,
) -> list[str]:
    """List Kepler long-cadence FITS keys in public anonymous AWS Open Data bucket `s3://stpubdata`."""
    kic9 = f"{int(kepid):09d}"
    kic4 = kic9[:4]
    prefix = f"kepler/public/lightcurves/{kic4}/{kic9}/"
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

    keys: list[str] = []
    continuation_token: str | None = None
    while True:
        list_url = f"{S3_STPUBDATA_URL}/?list-type=2&prefix={prefix}&max-keys=100"
        if continuation_token:
            list_url += f"&continuation-token={requests.utils.quote(continuation_token, safe='')}"
        resp = _http_get_with_retries(list_url, session=session, timeout=timeout)
        root = ET.fromstring(resp.text)
        for el in root.findall(".//s3:Key", ns):
            if el.text and el.text.endswith("_llc.fits"):
                keys.append(el.text)
        truncated = root.findtext("s3:IsTruncated", default="false", namespaces=ns)
        if truncated.lower() != "true":
            break
        continuation_token = root.findtext("s3:NextContinuationToken", namespaces=ns)
        if not continuation_token:
            break

    return sorted(set(keys))


def fetch_kepler_light_curve_s3(
    kepid: int,
    flux_column: str = "PDCSAP_FLUX",
    max_quarters: int | None = None,
    timeout: int = 25,
    session: requests.Session | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream and stitch Kepler long-cadence FITS directly in memory from `s3://stpubdata`."""
    sess = session or _get_thread_session()
    fits_keys = list_kepler_fits_s3(kepid=kepid, session=sess, timeout=timeout)
    if not fits_keys:
        raise ValueError(f"No long-cadence FITS keys listed on s3://stpubdata for KIC {kepid}")

    if max_quarters is not None and max_quarters > 0 and len(fits_keys) > max_quarters:
        fits_keys = fits_keys[:max_quarters]

    col_upper = flux_column.upper()
    time_parts: list[np.ndarray] = []
    flux_parts: list[np.ndarray] = []

    for key in fits_keys:
        f_resp = _http_get_with_retries(f"{S3_STPUBDATA_URL}/{key}", session=sess, timeout=timeout)
        parsed = _parse_kepler_fits_bytes(f_resp.content, col_upper)
        if parsed is not None:
            time_parts.append(parsed[0])
            flux_parts.append(parsed[1])

    return _stitch_quarter_parts(time_parts, flux_parts, kepid)


def fetch_kepler_light_curve_stsci(
    kepid: int,
    flux_column: str = "PDCSAP_FLUX",
    max_quarters: int | None = None,
    timeout: int = 25,
    session: requests.Session | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream and stitch Kepler long-cadence FITS directly in memory from STScI HTTPS."""
    kic9 = f"{int(kepid):09d}"
    kic4 = kic9[:4]
    dir_url = f"{STSCI_BASE_URL}/{kic4}/{kic9}/"
    sess = session or _get_thread_session()

    resp = _http_get_with_retries(dir_url, session=sess, timeout=timeout)
    fits_files = sorted(set(re.findall(r"kplr\d+-\d+_llc\.fits", resp.text)))
    if not fits_files:
        raise ValueError(f"No long-cadence FITS files listed at {dir_url}")

    if max_quarters is not None and max_quarters > 0 and len(fits_files) > max_quarters:
        fits_files = fits_files[:max_quarters]

    col_upper = flux_column.upper()
    time_parts: list[np.ndarray] = []
    flux_parts: list[np.ndarray] = []

    for fname in fits_files:
        f_resp = _http_get_with_retries(f"{dir_url}{fname}", session=sess, timeout=timeout)
        parsed = _parse_kepler_fits_bytes(f_resp.content, col_upper)
        if parsed is not None:
            time_parts.append(parsed[0])
            flux_parts.append(parsed[1])

    return _stitch_quarter_parts(time_parts, flux_parts, kepid)


def fetch_kepler_light_curve(
    kepid: int,
    download_dir: Path | None = None,
    flux_column: str = "pdcsap_flux",
    quality_bitmask: str = "default",
    max_quarters: int | None = None,
    prefer_stsci_direct: bool = True,
    source: str = "auto",
    allow_mast_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Download and stitch Kepler long-cadence light curves (S3 Open Data -> STScI direct)."""
    q_cap = max_quarters if (max_quarters is not None and max_quarters > 0) else None
    src = source.lower()
    errors: list[str] = []

    if prefer_stsci_direct and src in {"auto", "s3"}:
        try:
            return fetch_kepler_light_curve_s3(
                kepid=kepid,
                flux_column=flux_column,
                max_quarters=q_cap,
            )
        except Exception as exc:
            errors.append(f"s3={exc}")
            logger.debug("AWS Open Data S3 failed for KIC %s (%s).", kepid, exc)

    if prefer_stsci_direct and src in {"auto", "stsci"}:
        try:
            return fetch_kepler_light_curve_stsci(
                kepid=kepid,
                flux_column=flux_column,
                max_quarters=q_cap,
            )
        except Exception as exc:
            errors.append(f"stsci={exc}")
            logger.debug("STScI direct failed for KIC %s (%s).", kepid, exc)

    if not allow_mast_fallback:
        raise RuntimeError(f"Direct archive fetch failed for KIC {kepid} ({'; '.join(errors)})")

    import lightkurve as lk

    with _LIGHTKURVE_LOCK:
        target = f"KIC {int(kepid)}"
        search = lk.search_lightcurve(target, author="Kepler", exptime=1800)
        if len(search) == 0:
            search = lk.search_lightcurve(target, mission="Kepler")
        if len(search) == 0:
            raise ValueError(f"No Kepler light curves found on MAST for {target}.")

        if q_cap is not None and len(search) > q_cap:
            search = search[:q_cap]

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
    cache_dir: Path | None = None,
    cleanup_fits: bool = True,
    max_quarters: int | None = None,
    source: str = "auto",
    allow_mast_fallback: bool = False,
) -> list[tuple[dict[str, Any], LightCurveViews]]:
    """Fetch one star's Kepler FITS once, generate multi-view tensors for all its TCEs."""
    time_vals, flux_vals = fetch_kepler_light_curve(
        kepid=kepid,
        download_dir=cache_dir,
        flux_column=preproc_cfg.get("flux_column", "pdcsap_flux"),
        quality_bitmask=preproc_cfg.get("quality_bitmask", "default"),
        max_quarters=max_quarters,
        prefer_stsci_direct=True,
        source=source,
        allow_mast_fallback=allow_mast_fallback,
    )
    # Clean finite cadences and upward cosmic-ray outliers once per star
    t_clean, f_clean = remove_non_finite(time_vals, flux_vals)
    sigma_upper = float(preproc_cfg.get("outlier_sigma_upper", 4.0))
    sigma_lower = (
        float(preproc_cfg["outlier_sigma_lower"])
        if preproc_cfg.get("outlier_sigma_lower") is not None
        else None
    )
    t_clean, f_clean = remove_asymmetric_outliers(
        t_clean, f_clean, sigma_upper=sigma_upper, sigma_lower=sigma_lower
    )

    results: list[tuple[dict[str, Any], LightCurveViews]] = []
    try:
        for _, row in tce_rows.iterrows():
            views = generate_views(
                time=t_clean,
                flux=f_clean,
                period=float(row["tce_period"]),
                t0=float(row["tce_time0bk"]),
                duration_hours=float(row["tce_duration"]),
                detrend=True,
                detrend_method=preproc_cfg.get("detrend_method", "biweight"),
                global_num_bins=int(preproc_cfg.get("global_num_bins", 2001)),
                local_num_bins=int(preproc_cfg.get("local_num_bins", 201)),
                local_half_width_durations=float(preproc_cfg.get("local_half_width_durations", 4.0)),
                local_bin_width_durations=float(preproc_cfg.get("local_bin_width_durations", 0.16)),
                outlier_sigma_upper=sigma_upper,
                outlier_sigma_lower=sigma_lower,
                gap_width=float(preproc_cfg.get("gap_width_days", 0.75)),
                norm_eps=float(preproc_cfg.get("norm_eps", 1e-8)),
            )
            results.append((row.to_dict(), views))
    finally:
        if cleanup_fits and cache_dir is not None:
            _cleanup_star_fits(cache_dir, kepid)
    return results


def sample_stratified_stars(
    splits_df: pd.DataFrame,
    max_tces: int,
    seed: int = 42,
    max_period_days: float | None = None,
    include_showcase_holdout: bool = True,
) -> pd.DataFrame:
    """Select full DR24 or a stratified, kepid-intact subset preserving prevalence."""
    allowed_splits = ["train", "val", "test"]
    if include_showcase_holdout:
        allowed_splits.append("showcase_holdout")

    work = splits_df.loc[splits_df["split"].isin(allowed_splits)].copy()
    if max_period_days is not None and max_period_days > 0:
        work = work.loc[work["tce_period"] <= max_period_days].copy()

    if max_tces <= 0 or max_tces >= len(work):
        return work.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    pool = work.loc[work["split"].isin(["train", "val", "test"])].copy()
    total_pool = max(len(pool), 1)
    selected_kepids: list[int] = []

    for split_name in ["train", "val", "test"]:
        sub = pool.loc[pool["split"] == split_name]
        if len(sub) == 0:
            continue
        split_frac = len(sub) / float(total_pool)
        target_n = max(12, int(round(max_tces * split_frac)))
        star_cls = sub.groupby("kepid")["av_training_set"].first()
        cls_counts = sub["av_training_set"].value_counts(normalize=True).to_dict()

        for cls_name, cls_frac in cls_counts.items():
            quota = max(2, int(round(target_n * float(cls_frac))))
            candidates = star_cls.index[star_cls == cls_name].to_numpy()
            rng.shuffle(candidates)
            count = 0
            for k in candidates:
                selected_kepids.append(int(k))
                count += int((sub["kepid"] == k).sum())
                if count >= quota:
                    break

    return pool.loc[pool["kepid"].isin(set(selected_kepids))].reset_index(drop=True)


def record_from_views(row: dict[str, Any], views: LightCurveViews) -> dict[str, Any]:
    """Convert a catalog row + LightCurveViews into an HDF5-ready float32 record."""
    return {
        "tce_id": str(row["tce_id"]),
        "kepid": int(row["kepid"]),
        "label": int(row["label"]),
        "av_training_set": str(row["av_training_set"]),
        "split": str(row["split"]),
        "random_tce_split": str(row["random_tce_split"]),
        "tce_period": np.float32(row["tce_period"]),
        "tce_duration": np.float32(row["tce_duration"]),
        "tce_depth": np.float32(row["tce_depth"]) if pd.notna(row.get("tce_depth")) else np.float32(np.nan),
        "tce_model_snr": (
            np.float32(row["tce_model_snr"]) if pd.notna(row.get("tce_model_snr")) else np.float32(np.nan)
        ),
        "global_view": np.asarray(views.global_view, dtype=np.float32),
        "local_view": np.asarray(views.local_view, dtype=np.float32),
        "odd_view": np.asarray(views.odd_view, dtype=np.float32),
        "even_view": np.asarray(views.even_view, dtype=np.float32),
        "secondary_view": np.asarray(views.secondary_view, dtype=np.float32),
    }


def write_multiview_h5(
    out_path: Path,
    records: list[dict[str, Any]],
    compression_opts: int = 4,
) -> None:
    """Atomically write compact float32 multi-view arrays + TCE metadata to HDF5."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    str_dt = h5py.string_dtype(encoding="utf-8")
    tmp_path = out_path.with_suffix(".h5.tmp")
    sorted_recs = sorted(records, key=lambda r: (int(r["kepid"]), str(r["tce_id"])))

    with h5py.File(tmp_path, "w") as hf:
        hf.create_dataset("tce_id", data=np.asarray([r["tce_id"] for r in sorted_recs], dtype=object), dtype=str_dt)
        hf.create_dataset("kepid", data=np.asarray([r["kepid"] for r in sorted_recs], dtype=np.int64))
        hf.create_dataset("label", data=np.asarray([r["label"] for r in sorted_recs], dtype=np.int64))
        hf.create_dataset(
            "av_training_set",
            data=np.asarray([r["av_training_set"] for r in sorted_recs], dtype=object),
            dtype=str_dt,
        )
        hf.create_dataset("split", data=np.asarray([r["split"] for r in sorted_recs], dtype=object), dtype=str_dt)
        hf.create_dataset(
            "random_tce_split",
            data=np.asarray([r["random_tce_split"] for r in sorted_recs], dtype=object),
            dtype=str_dt,
        )
        hf.create_dataset("tce_period", data=np.asarray([r["tce_period"] for r in sorted_recs], dtype=np.float32))
        hf.create_dataset("tce_duration", data=np.asarray([r["tce_duration"] for r in sorted_recs], dtype=np.float32))
        hf.create_dataset("tce_depth", data=np.asarray([r["tce_depth"] for r in sorted_recs], dtype=np.float32))
        hf.create_dataset(
            "tce_model_snr", data=np.asarray([r["tce_model_snr"] for r in sorted_recs], dtype=np.float32)
        )
        for key in ["global_view", "local_view", "odd_view", "even_view", "secondary_view"]:
            hf.create_dataset(
                key,
                data=np.stack([np.asarray(r[key], dtype=np.float32) for r in sorted_recs]),
                compression="gzip",
                compression_opts=compression_opts,
            )
        hf.attrs["has_multiview"] = True
    tmp_path.replace(out_path)


VIEW_KEYS = ("global_view", "local_view", "odd_view", "even_view", "secondary_view")
META_STR_KEYS = ("tce_id", "av_training_set", "split", "random_tce_split")
SCALAR_FLOAT_KEYS = ("tce_period", "tce_duration", "tce_depth", "tce_model_snr")


def records_to_multiview_arrays(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Convert sorted TCE view records into compact non-pickled NumPy arrays with finite checks."""
    if not records:
        raise ValueError("Cannot convert empty record list to arrays.")
    sorted_recs = sorted(records, key=lambda r: (int(r["kepid"]), str(r["tce_id"])))
    arrays: dict[str, np.ndarray] = {
        "tce_id": np.asarray([str(r["tce_id"]) for r in sorted_recs], dtype=str),
        "kepid": np.asarray([int(r["kepid"]) for r in sorted_recs], dtype=np.int64),
        "label": np.asarray([int(r["label"]) for r in sorted_recs], dtype=np.int64),
        "av_training_set": np.asarray([str(r["av_training_set"]) for r in sorted_recs], dtype=str),
        "split": np.asarray([str(r["split"]) for r in sorted_recs], dtype=str),
        "random_tce_split": np.asarray(
            [str(r.get("random_tce_split", r["split"])) for r in sorted_recs], dtype=str
        ),
    }
    for fkey in SCALAR_FLOAT_KEYS:
        arrays[fkey] = np.asarray([np.float32(r.get(fkey, np.nan)) for r in sorted_recs], dtype=np.float32)
    for vkey in VIEW_KEYS:
        arr = np.stack([np.asarray(r[vkey], dtype=np.float32) for r in sorted_recs], axis=0)
        if not bool(np.all(np.isfinite(arr))):
            n_bad = int((~np.isfinite(arr)).sum())
            raise ValueError(f"Non-finite values detected in {vkey}: {n_bad}")
        arrays[vkey] = arr
    return arrays


def write_multiview_npz(
    out_path: Path,
    data: list[dict[str, Any]] | dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Atomically write compact float32 multi-view arrays + metadata to uncompressed NPZ."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = records_to_multiview_arrays(data) if isinstance(data, list) else data
    tmp_path = out_path.with_suffix(".npz.tmp")
    with tmp_path.open("wb") as handle:
        np.savez(handle, **arrays)
    tmp_path.replace(out_path)
    return arrays


def read_multiview_npz(npz_path: Path) -> dict[str, np.ndarray]:
    """Read an uncompressed or compressed `.npz` multi-view archive without pickling."""
    with np.load(npz_path, allow_pickle=False) as hf:
        return {k: hf[k] for k in hf.files}


def merge_multiview_npz_shards(shard_paths: list[Path], out_path: Path) -> dict[str, np.ndarray]:
    """Merge resumable `.npz` shard files into one deduplicated, sorted multi-view `.npz` archive."""
    chunks: list[dict[str, np.ndarray]] = []
    for sp in sorted(shard_paths):
        if sp.exists():
            chunks.append(read_multiview_npz(sp))
    if not chunks:
        raise RuntimeError("No records found across NPZ shards to merge.")

    keys = list(chunks[0].keys())
    merged: dict[str, np.ndarray] = {
        k: np.concatenate([c[k] for c in chunks], axis=0) for k in keys
    }
    # Deduplicate by tce_id (keeping latest occurrence) and sort deterministically by (kepid, tce_id)
    seen: dict[str, int] = {}
    for idx, tid in enumerate(merged["tce_id"]):
        seen[str(tid)] = idx
    keep_idx = list(seen.values())
    keep_idx.sort(key=lambda i: (int(merged["kepid"][i]), str(merged["tce_id"][i])))
    idx_arr = np.asarray(keep_idx, dtype=np.int64)
    sorted_arrays = {k: merged[k][idx_arr] for k in keys}
    for vkey in VIEW_KEYS:
        if not bool(np.all(np.isfinite(sorted_arrays[vkey]))):
            n_bad = int((~np.isfinite(sorted_arrays[vkey])).sum())
            raise AssertionError(f"Non-finite values detected in merged {vkey}: {n_bad}")
    return write_multiview_npz(out_path, sorted_arrays)


def build_metadata_table_from_arrays(arrays: dict[str, np.ndarray]) -> pd.DataFrame:
    """Build catalog metadata DataFrame aligned row-for-row with a multi-view archive."""
    data: dict[str, Any] = {
        "row_idx": np.arange(len(arrays["tce_id"]), dtype=np.int64),
        "tce_id": np.asarray(arrays["tce_id"]).astype(str),
        "kepid": np.asarray(arrays["kepid"], dtype=np.int64),
        "label": np.asarray(arrays["label"], dtype=np.int64),
        "av_training_set": np.asarray(arrays["av_training_set"]).astype(str),
        "split": np.asarray(arrays["split"]).astype(str),
    }
    if "random_tce_split" in arrays:
        data["random_tce_split"] = np.asarray(arrays["random_tce_split"]).astype(str)
    for fkey in SCALAR_FLOAT_KEYS:
        if fkey in arrays:
            data[fkey] = np.asarray(arrays[fkey], dtype=np.float32)
    return pd.DataFrame(data)


def build_physics_table_from_arrays(
    arrays: dict[str, np.ndarray],
    output_parquet: Path,
) -> Path:
    """Compute physics features from in-memory float32 view arrays and write Parquet."""
    dur_phase = (
        (np.asarray(arrays["tce_duration"], dtype=np.float64) / 24.0)
        / np.maximum(np.asarray(arrays["tce_period"], dtype=np.float64), 1e-4)
        if "tce_duration" in arrays and "tce_period" in arrays
        else None
    )
    feats_df = extract_feature_matrix(
        np.asarray(arrays["global_view"], dtype=np.float32),
        np.asarray(arrays["local_view"], dtype=np.float32),
        odd_views=np.asarray(arrays["odd_view"], dtype=np.float32) if "odd_view" in arrays else None,
        even_views=np.asarray(arrays["even_view"], dtype=np.float32) if "even_view" in arrays else None,
        secondary_views=(
            np.asarray(arrays["secondary_view"], dtype=np.float32) if "secondary_view" in arrays else None
        ),
        transit_durations_phase=dur_phase,
    )
    for col in feats_df.columns:
        feats_df[col] = feats_df[col].astype(np.float32)

    meta_df = pd.DataFrame(
        {
            "tce_id": np.asarray(arrays["tce_id"]).astype(str),
            "kepid": np.asarray(arrays["kepid"], dtype=np.int64),
            "label": np.asarray(arrays["label"], dtype=np.int64),
            "av_training_set": np.asarray(arrays["av_training_set"]).astype(str),
            "split": np.asarray(arrays["split"]).astype(str),
        }
    )
    out_df = pd.concat([meta_df, feats_df], axis=1)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output_parquet, index=False)
    logger.info("Saved physics feature table (%d rows x %d cols) to %s", len(out_df), out_df.shape[1], output_parquet)
    return output_parquet


def _read_h5_records(h5_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with h5py.File(h5_path, "r") as hf:
        n = len(hf["tce_id"])
        tce_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["tce_id"][:]]
        kepids = hf["kepid"][:]
        labels = hf["label"][:]
        av_cls = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["av_training_set"][:]]
        splits = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["split"][:]]
        rand_splits = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["random_tce_split"][:]]
        periods = hf["tce_period"][:]
        durations = hf["tce_duration"][:]
        depths = hf["tce_depth"][:]
        snrs = hf["tce_model_snr"][:]
        g = hf["global_view"][:]
        loc = hf["local_view"][:]
        odd = hf["odd_view"][:]
        even = hf["even_view"][:]
        sec = hf["secondary_view"][:]

        for i in range(n):
            records.append(
                {
                    "tce_id": tce_ids[i],
                    "kepid": int(kepids[i]),
                    "label": int(labels[i]),
                    "av_training_set": av_cls[i],
                    "split": splits[i],
                    "random_tce_split": rand_splits[i],
                    "tce_period": np.float32(periods[i]),
                    "tce_duration": np.float32(durations[i]),
                    "tce_depth": np.float32(depths[i]),
                    "tce_model_snr": np.float32(snrs[i]),
                    "global_view": g[i],
                    "local_view": loc[i],
                    "odd_view": odd[i],
                    "even_view": even[i],
                    "secondary_view": sec[i],
                }
            )
    return records


def merge_multiview_shards(shard_paths: list[Path], out_path: Path) -> int:
    """Merge sharded HDF5 files into a single deduplicated, sorted multi-view HDF5 archive."""
    by_id: dict[str, dict[str, Any]] = {}
    for sp in sorted(shard_paths):
        if not sp.exists():
            continue
        for rec in _read_h5_records(sp):
            by_id[rec["tce_id"]] = rec
    records = list(by_id.values())
    if not records:
        raise RuntimeError("No records found across HDF5 shards to merge.")
    write_multiview_h5(out_path, records)
    return len(records)


def extract_split_h5(full_h5: Path, out_h5: Path, splits: tuple[str, ...] = ("test",)) -> int:
    """Write a compact HDF5 containing only selected splits (e.g. test-only slice for deployment)."""
    allowed = set(splits)
    records = [r for r in _read_h5_records(full_h5) if r["split"] in allowed]
    if not records:
        raise RuntimeError(f"No rows matching splits={sorted(allowed)} in {full_h5}")
    write_multiview_h5(out_h5, records)
    return len(records)


def build_physics_table_from_h5(h5_path: Path, output_parquet: Path) -> Path:
    """Precompute physics features from HDF5 float32 views and save as compact Parquet."""
    with h5py.File(h5_path, "r") as hf:
        arrays: dict[str, np.ndarray] = {
            "tce_id": np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["tce_id"][:]], dtype=str),
            "kepid": hf["kepid"][:].astype(np.int64),
            "label": hf["label"][:].astype(np.int64),
            "av_training_set": np.asarray(
                [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["av_training_set"][:]],
                dtype=str,
            ),
            "split": np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["split"][:]], dtype=str),
            "global_view": hf["global_view"][:].astype(np.float32),
            "local_view": hf["local_view"][:].astype(np.float32),
        }
        for opt in ("odd_view", "even_view", "secondary_view", "tce_duration", "tce_period"):
            if opt in hf:
                arrays[opt] = hf[opt][:].astype(np.float32)
    return build_physics_table_from_arrays(arrays, output_parquet)


def build_multiview_hdf5_from_mast(
    config_path: str | Path = "configs/data.yaml",
    output_h5: Path | None = None,
    max_tces: int = 0,
    max_quarters: int | None = 0,
    workers: int = 24,
    cleanup_fits: bool = True,
    source: str = "auto",
    allow_mast_fallback: bool = False,
    shard_stars: int = 250,
    physics_parquet: Path | None = None,
) -> dict[str, Any]:
    """Stream Kepler FITS in sharded chunks into a deduplicated multi-view HDF5 dataset."""
    cfg = load_yaml(config_path)
    root = get_project_root()
    splits_df = pd.read_parquet(root / cfg["paths"]["catalog_splits"])

    q_cap = max_quarters if (max_quarters is not None and max_quarters > 0) else None
    max_period = float(q_cap * 20.0) if q_cap is not None else None
    target_df = sample_stratified_stars(
        splits_df,
        max_tces=max_tces,
        seed=cfg["seed"],
        max_period_days=max_period,
        include_showcase_holdout=(max_tces <= 0),
    )

    out_path = Path(output_h5) if output_h5 is not None else (root / cfg["paths"]["multiview_h5"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = out_path.parent / f".{out_path.stem}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = root / cfg["paths"]["fits_cache"]
    if allow_mast_fallback:
        cache_dir.mkdir(parents=True, exist_ok=True)

    existing_ids: set[str] = set()
    shard_paths: list[Path] = sorted(shard_dir.glob("shard_*.h5"))
    if out_path.exists():
        with h5py.File(out_path, "r") as hf:
            existing_ids.update(
                x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["tce_id"][:]
            )
    for sp in shard_paths:
        with h5py.File(sp, "r") as hf:
            existing_ids.update(
                x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["tce_id"][:]
            )

    pending_groups: list[tuple[int, pd.DataFrame]] = []
    for kepid, group in target_df.groupby("kepid", sort=True):
        pending = group.loc[~group["tce_id"].isin(existing_ids)]
        if len(pending) > 0:
            pending_groups.append((int(kepid), pending.copy()))

    eff_workers = max(1, min(int(workers), MAX_CONCURRENT_WORKERS))
    if workers > MAX_CONCURRENT_WORKERS:
        logger.warning("Capping concurrency from %d to %d workers.", workers, MAX_CONCURRENT_WORKERS)

    logger.info(
        "Streaming %d pending Kepler stars (%d TCEs) with %d workers (source=%s, max_quarters=%s)...",
        len(pending_groups),
        sum(len(g) for _, g in pending_groups),
        eff_workers,
        source,
        q_cap,
    )

    buffer_records: list[dict[str, Any]] = []
    failed_stars: list[dict[str, Any]] = []
    skipped_tces = 0
    downloaded_stars = 0
    next_shard_idx = len(shard_paths)

    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        future_map = {
            pool.submit(
                process_single_star_tces,
                kepid,
                pending,
                cfg["preprocessing"],
                cache_dir if allow_mast_fallback else None,
                cleanup_fits,
                q_cap,
                source,
                allow_mast_fallback,
            ): (kepid, len(pending))
            for kepid, pending in pending_groups
        }
        for fut in tqdm(as_completed(future_map), total=len(future_map), desc=f"Streaming Kepler ({source})"):
            kepid, n_tces = future_map[fut]
            try:
                processed = fut.result()
                downloaded_stars += 1
                for row_dict, views in processed:
                    buffer_records.append(record_from_views(row_dict, views))
            except Exception as exc:
                skipped_tces += n_tces
                failed_stars.append({"kepid": kepid, "n_tces": n_tces, "error": str(exc)})
                logger.warning("Skipping KIC %s (%d TCEs): %s", kepid, n_tces, exc)

            if len(buffer_records) >= max(1, shard_stars):
                sp = shard_dir / f"shard_{next_shard_idx:05d}.h5"
                write_multiview_h5(sp, buffer_records, compression_opts=1)
                shard_paths.append(sp)
                buffer_records.clear()
                next_shard_idx += 1

    if buffer_records:
        sp = shard_dir / f"shard_{next_shard_idx:05d}.h5"
        write_multiview_h5(sp, buffer_records, compression_opts=1)
        shard_paths.append(sp)
        buffer_records.clear()

    if out_path.exists():
        shard_paths.insert(0, out_path)
    total_tces = merge_multiview_shards(shard_paths, out_path)
    for sp in shard_paths:
        if sp != out_path:
            sp.unlink(missing_ok=True)
    shutil.rmtree(shard_dir, ignore_errors=True)

    if physics_parquet is not None:
        build_physics_table_from_h5(out_path, Path(physics_parquet))

    with h5py.File(out_path, "r") as hf:
        unique_stars = int(len(np.unique(hf["kepid"][:])))
        splits_arr = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["split"][:]]
        cls_arr = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["av_training_set"][:]]

    split_counts = {k: int(splits_arr.count(k)) for k in sorted(set(splits_arr))}
    class_counts = {k: int(cls_arr.count(k)) for k in sorted(set(cls_arr))}
    stats: dict[str, Any] = {
        "target_stars": int(target_df["kepid"].nunique()),
        "target_tces": int(len(target_df)),
        "downloaded_stars": downloaded_stars,
        "failed_stars": len(failed_stars),
        "skipped_tces": skipped_tces,
        "processed_tces": total_tces,
        "unique_stars": unique_stars,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "failed_star_samples": failed_stars[:50],
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Saved multi-view HDF5 dataset to %s | stats=%s", out_path, {k: v for k, v in stats.items() if k != "failed_star_samples"})
    return stats


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Stream real NASA Kepler light curves into multi-view HDF5.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--output-h5", default=None)
    parser.add_argument("--physics-parquet", default=None)
    parser.add_argument("--max-tces", type=int, default=0, help="0 streams all DR24 TCEs.")
    parser.add_argument("--max-quarters", type=int, default=0, help="0 streams all Kepler Q0-Q17 quarters.")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--source", choices=["auto", "s3", "stsci"], default="auto")
    parser.add_argument("--allow-mast-fallback", action="store_true")
    parser.add_argument("--keep-fits", action="store_true")
    args = parser.parse_args()
    stats = build_multiview_hdf5_from_mast(
        config_path=args.config,
        output_h5=Path(args.output_h5) if args.output_h5 else None,
        max_tces=args.max_tces,
        max_quarters=args.max_quarters,
        workers=args.workers,
        cleanup_fits=not args.keep_fits,
        source=args.source,
        allow_mast_fallback=args.allow_mast_fallback,
        physics_parquet=Path(args.physics_parquet) if args.physics_parquet else None,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
