"""Mission-agnostic photometry loader: Kepler (with centroids), TESS 2-min SPOC, and custom CSV/FITS."""

from __future__ import annotations

import io
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

from exoplanet_finder.data.mast_stream import (
    _LIGHTKURVE_LOCK,
    HTTP_HEADERS,
    KEPLER_DEFAULT_QUALITY_BITMASK,
    STSCI_BASE_URL,
    _cleanup_star_fits,
)

logger = logging.getLogger(__name__)

# Well-known showcase star aliases -> (mission, numeric_id)
KNOWN_TARGET_ALIASES: dict[str, tuple[str, str]] = {
    "kepler-90": ("kepler", "11442793"),
    "kepler-90i": ("kepler", "11442793"),
    "kepler-10": ("kepler", "11904151"),
    "kepler-10b": ("kepler", "11904151"),
    "kepler-80": ("kepler", "4852528"),
    "kepler-80g": ("kepler", "4852528"),
    "toi-700": ("tess", "TIC 150428135"),
    "toi-700 d": ("tess", "TIC 150428135"),
    "pi mensae": ("tess", "TIC 261136679"),
    "hd 21749": ("tess", "TIC 279741379"),
}


@dataclass
class LightCurvePayload:
    """Unified mission-agnostic time-series photometry container."""

    target_id: str
    mission: str  # "kepler", "tess", or "custom"
    time: np.ndarray
    flux: np.ndarray
    centroid_x: np.ndarray | None = None
    centroid_y: np.ndarray | None = None
    n_segments: int = 1
    cadence_minutes: float = 29.4
    metadata: dict[str, Any] = field(default_factory=dict)


def _extract_centroid_col(data: Any, col_name: str, valid: np.ndarray) -> np.ndarray | None:
    names = {n.upper() for n in data.columns.names} if hasattr(data, "columns") else set()
    if col_name.upper() not in names:
        return None
    arr = np.asarray(data[col_name.upper()], dtype=np.float64)[valid]
    finite = np.isfinite(arr)
    if finite.sum() < 5:
        return None
    med = float(np.median(arr[finite]))
    # Zero-center per quarter/sector so spacecraft roll offsets don't create fake jumps
    out = np.where(finite, arr - med, 0.0)
    return out


def fetch_kepler_payload(
    kepid: int,
    max_quarters: int | None = None,
    flux_column: str = "PDCSAP_FLUX",
    timeout: int = 25,
) -> LightCurvePayload:
    """Stream Kepler long-cadence PDCSAP_FLUX + MOM_CENTR1/2 centroids directly in memory."""
    kic9 = f"{int(kepid):09d}"
    kic4 = kic9[:4]
    dir_url = f"{STSCI_BASE_URL}/{kic4}/{kic9}/"

    session = requests.Session()
    session.headers.update(HTTP_HEADERS)
    resp = session.get(dir_url, timeout=timeout)
    resp.raise_for_status()

    fits_files = sorted(set(re.findall(r"kplr\d+-\d+_llc\.fits", resp.text)))
    if not fits_files:
        raise ValueError(f"No Kepler long-cadence FITS files found for KIC {kepid}.")
    if max_quarters is not None and len(fits_files) > max_quarters:
        fits_files = fits_files[:max_quarters]

    col_upper = flux_column.upper()
    t_parts: list[np.ndarray] = []
    f_parts: list[np.ndarray] = []
    cx_parts: list[np.ndarray] = []
    cy_parts: list[np.ndarray] = []
    has_centroids = True

    def _fetch_quarter(fname: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None] | None:
        with requests.get(f"{dir_url}{fname}", headers=HTTP_HEADERS, timeout=timeout) as f_resp:
            f_resp.raise_for_status()
            raw_bytes = f_resp.content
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

            cx = _extract_centroid_col(data, "MOM_CENTR1", valid)
            cy = _extract_centroid_col(data, "MOM_CENTR2", valid)
            return t_v, f_v / med, cx, cy

    session.close()
    with ThreadPoolExecutor(max_workers=min(8, len(fits_files))) as pool:
        for res in pool.map(_fetch_quarter, fits_files):
            if res is None:
                continue
            t_v, f_norm, cx, cy = res
            if cx is None or cy is None:
                has_centroids = False
            else:
                cx_parts.append(cx)
                cy_parts.append(cy)
            t_parts.append(t_v)
            f_parts.append(f_norm)

    if not t_parts:
        raise ValueError(f"No valid Kepler cadences found for KIC {kepid}.")

    all_t = np.concatenate(t_parts)
    all_f = np.concatenate(f_parts)
    order = np.argsort(all_t)

    centroid_x = np.concatenate(cx_parts)[order] if has_centroids and len(cx_parts) == len(t_parts) else None
    centroid_y = np.concatenate(cy_parts)[order] if has_centroids and len(cy_parts) == len(t_parts) else None

    dt_med = float(np.median(np.diff(all_t[order]))) * 1440.0 if len(all_t) > 10 else 29.4
    return LightCurvePayload(
        target_id=f"KIC {int(kepid)}",
        mission="kepler",
        time=all_t[order],
        flux=all_f[order],
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        n_segments=len(t_parts),
        cadence_minutes=round(dt_med, 2),
        metadata={"kepid": int(kepid), "quarters_loaded": len(t_parts), "source": "STScI Direct HTTPS"},
    )


def fetch_tess_payload(
    target: str,
    max_sectors: int = 3,
    cache_dir: Path | None = None,
) -> LightCurvePayload:
    """Fetch TESS 2-minute SPOC PDCSAP_FLUX + centroid motion via Lightkurve."""
    import lightkurve as lk

    with _LIGHTKURVE_LOCK:
        search = lk.search_lightcurve(target, mission="TESS", author="SPOC", exptime=120)
        if len(search) == 0:
            search = lk.search_lightcurve(target, mission="TESS")
        if len(search) == 0:
            raise ValueError(f"No TESS light curves found on MAST for '{target}'.")
        if max_sectors is not None and len(search) > max_sectors:
            search = search[:max_sectors]

        dl_str = str(cache_dir) if cache_dir is not None else None
        lcc = search.download_all(download_dir=dl_str, flux_column="pdcsap_flux")
        if lcc is None or len(lcc) == 0:
            raise ValueError(f"Failed to download TESS light curves for '{target}'.")

        t_parts: list[np.ndarray] = []
        f_parts: list[np.ndarray] = []
        cx_parts: list[np.ndarray] = []
        cy_parts: list[np.ndarray] = []
        has_centroids = True

        for lc in lcc:
            t = np.asarray(lc.time.value, dtype=np.float64)
            f = np.asarray(lc.flux.value, dtype=np.float64)
            valid = np.isfinite(t) & np.isfinite(f)
            if valid.sum() < 10:
                continue
            med = float(np.median(f[valid]))
            if med <= 0.0:
                continue
            t_parts.append(t[valid])
            f_parts.append(f[valid] / med)

            if "mom_centr1" in lc.colnames and "mom_centr2" in lc.colnames:
                cx = np.asarray(lc["mom_centr1"].value, dtype=np.float64)[valid]
                cy = np.asarray(lc["mom_centr2"].value, dtype=np.float64)[valid]
                cx_ok = np.isfinite(cx)
                cy_ok = np.isfinite(cy)
                if cx_ok.any() and cy_ok.any():
                    cx_parts.append(np.where(cx_ok, cx - np.median(cx[cx_ok]), 0.0))
                    cy_parts.append(np.where(cy_ok, cy - np.median(cy[cy_ok]), 0.0))
                else:
                    has_centroids = False
            else:
                has_centroids = False

    if cache_dir is not None:
        m = re.search(r"(\d+)", target)
        if m:
            _cleanup_star_fits(cache_dir, int(m.group(1)))

    if not t_parts:
        raise ValueError(f"No valid TESS cadences extracted for '{target}'.")

    all_t = np.concatenate(t_parts)
    all_f = np.concatenate(f_parts)
    order = np.argsort(all_t)
    centroid_x = np.concatenate(cx_parts)[order] if has_centroids and len(cx_parts) == len(t_parts) else None
    centroid_y = np.concatenate(cy_parts)[order] if has_centroids and len(cy_parts) == len(t_parts) else None

    dt_med = float(np.median(np.diff(all_t[order]))) * 1440.0 if len(all_t) > 10 else 2.0
    return LightCurvePayload(
        target_id=target.upper(),
        mission="tess",
        time=all_t[order],
        flux=all_f[order],
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        n_segments=len(t_parts),
        cadence_minutes=round(dt_med, 2),
        metadata={"sectors_loaded": len(t_parts), "source": "MAST TESS SPOC"},
    )


def parse_uploaded_light_curve(file_bytes: bytes, filename: str) -> LightCurvePayload:
    """Parse an arbitrary user-uploaded CSV, TSV, or FITS light curve (Kepler/TESS/PLATO-ready)."""
    lower = filename.lower()
    if lower.endswith((".fits", ".fit", ".fts")):
        with fits.open(io.BytesIO(file_bytes), memmap=False) as hdul:
            hdu = hdul["LIGHTCURVE"] if "LIGHTCURVE" in hdul else hdul[1]
            data = hdu.data
            cols_map = {c.lower(): c for c in data.columns.names}
            t_col = next((cols_map[k] for k in ["time", "bjd", "bkjd", "btjd", "jd"] if k in cols_map), None)
            f_col = next(
                (cols_map[k] for k in ["pdcsap_flux", "flux", "sap_flux", "det_flux"] if k in cols_map),
                None,
            )
            if t_col is None or f_col is None:
                raise ValueError(f"FITS file missing recognizable TIME/FLUX columns: {list(cols_map.values())}")
            t = np.asarray(data[t_col], dtype=np.float64)
            f = np.asarray(data[f_col], dtype=np.float64)
            valid = np.isfinite(t) & np.isfinite(f)
            cx = _extract_centroid_col(data, "MOM_CENTR1", valid)
            cy = _extract_centroid_col(data, "MOM_CENTR2", valid)
            t, f = t[valid], f[valid]
    else:
        sep = "\t" if lower.endswith(".tsv") else ","
        df = pd.read_csv(io.BytesIO(file_bytes), sep=sep)
        cols_map = {c.strip().lower(): c for c in df.columns}
        t_col = next(
            (cols_map[k] for k in ["time", "bjd", "bkjd", "btjd", "jd", "t", "days"] if k in cols_map),
            df.columns[0],
        )
        f_col = next(
            (
                cols_map[k]
                for k in ["pdcsap_flux", "flux", "sap_flux", "brightness", "norm_flux", "f"]
                if k in cols_map
            ),
            df.columns[1] if len(df.columns) > 1 else None,
        )
        if f_col is None:
            raise ValueError("Uploaded table must contain at least two columns (time and flux).")
        t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=np.float64)
        f = pd.to_numeric(df[f_col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(t) & np.isfinite(f)
        cx_col = next((cols_map[k] for k in ["centroid_x", "mom_centr1", "cx"] if k in cols_map), None)
        cy_col = next((cols_map[k] for k in ["centroid_y", "mom_centr2", "cy"] if k in cols_map), None)
        cx = pd.to_numeric(df[cx_col], errors="coerce").to_numpy(dtype=np.float64)[valid] if cx_col else None
        cy = pd.to_numeric(df[cy_col], errors="coerce").to_numpy(dtype=np.float64)[valid] if cy_col else None
        t, f = t[valid], f[valid]

    if len(t) < 30:
        raise ValueError(f"Uploaded light curve has too few valid data points ({len(t)} < 30).")

    order = np.argsort(t)
    t, f = t[order], f[order]
    med = float(np.median(f))
    if abs(med) > 1e-8:
        f = f / med
    if cx is not None:
        cx = np.nan_to_num(cx[order], nan=0.0)
        cx = cx - float(np.median(cx))
    if cy is not None:
        cy = np.nan_to_num(cy[order], nan=0.0)
        cy = cy - float(np.median(cy))

    dt_med = float(np.median(np.diff(t))) * 1440.0 if len(t) > 10 else 30.0
    return LightCurvePayload(
        target_id=Path(filename).stem,
        mission="custom",
        time=t,
        flux=f,
        centroid_x=cx,
        centroid_y=cy,
        n_segments=1,
        cadence_minutes=round(dt_med, 2),
        metadata={"filename": filename, "n_points": int(len(t)), "source": "Custom Upload"},
    )


def load_mission_light_curve(
    target: str,
    mission: str = "auto",
    max_segments: int | None = 6,
    cache_dir: Path | None = None,
) -> LightCurvePayload:
    """Resolve star name / KIC / TIC and fetch mission photometry cleanly."""
    clean = target.strip()
    key = clean.lower()
    resolved_mission = mission.lower()
    resolved_target = clean

    if key in KNOWN_TARGET_ALIASES:
        resolved_mission, resolved_target = KNOWN_TARGET_ALIASES[key]
    elif resolved_mission == "auto":
        if key.startswith(("tic", "toi")):
            resolved_mission = "tess"
        elif key.startswith(("kic", "kepler", "koi")) or re.fullmatch(r"\d{6,9}", clean):
            resolved_mission = "kepler"
        else:
            resolved_mission = "tess"

    if resolved_mission == "kepler":
        m = re.search(r"(\d+)", resolved_target)
        if not m:
            raise ValueError(f"Could not extract numeric KIC ID from '{target}'.")
        return fetch_kepler_payload(kepid=int(m.group(1)), max_quarters=max_segments)

    if resolved_mission == "tess":
        return fetch_tess_payload(target=resolved_target, max_sectors=max_segments or 3, cache_dir=cache_dir)

    raise ValueError(f"Unsupported mission: {mission}")
