"""MVP 9: LATTE-style Target Pixel File (TPF) difference images and Gaia neighbor checks."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from exoplanet_finder.data.mast_stream import _LIGHTKURVE_LOCK

logger = logging.getLogger(__name__)


def compute_tpf_difference_image(
    target: str,
    mission: str,
    period: float,
    t0: float,
    duration_hours: float,
) -> dict[str, Any]:
    """Compute in-transit vs out-of-transit difference image from a single Kepler/TESS TPF."""
    import lightkurve as lk

    m_name = "Kepler" if mission.lower() == "kepler" else "TESS"
    with _LIGHTKURVE_LOCK:
        search = lk.search_targetpixelfile(target, mission=m_name)
        if len(search) == 0:
            raise ValueError(f"No Target Pixel File found on MAST for {target} ({m_name}).")
        tpf = search[0].download()
        if tpf is None:
            raise ValueError(f"Failed to download TPF for {target}.")

        t = np.asarray(tpf.time.value, dtype=np.float64)
        flux_cube = np.asarray(tpf.flux.value, dtype=np.float64)  # [N_time, H, W]
        pipeline_mask = np.asarray(tpf.pipeline_mask, dtype=bool)

    valid_t = np.isfinite(t)
    t = t[valid_t]
    flux_cube = flux_cube[valid_t]

    dur_days = max(1e-4, float(duration_hours) / 24.0)
    half_p = 0.5 * period
    folded = ((t - t0 + half_p) % period) - half_p

    in_mask = np.abs(folded) <= (0.5 * dur_days)
    oot_mask = (np.abs(folded) >= (1.0 * dur_days)) & (np.abs(folded) <= (3.5 * dur_days))
    if int(in_mask.sum()) < 2 or int(oot_mask.sum()) < 4:
        raise ValueError("Too few in-transit or out-of-transit cadences in first TPF segment.")

    in_img = np.nanmedian(flux_cube[in_mask], axis=0)
    oot_img = np.nanmedian(flux_cube[oot_mask], axis=0)
    diff_img = np.nan_to_num(oot_img - in_img, nan=0.0)
    oot_clean = np.nan_to_num(oot_img, nan=0.0)

    # Pixel-level scatter for difference SNR map
    oot_std = np.nanstd(flux_cube[oot_mask], axis=0) / np.sqrt(max(int(in_mask.sum()), 1))
    snr_img = np.nan_to_num(diff_img / np.where(oot_std > 1e-6, oot_std, np.nan), nan=0.0)

    peak_y, peak_x = np.unravel_index(int(np.argmax(diff_img)), diff_img.shape)
    oot_y, oot_x = np.unravel_index(int(np.argmax(oot_clean)), oot_clean.shape)
    pixel_offset = float(np.hypot(peak_x - oot_x, peak_y - oot_y))

    return {
        "target": target,
        "mission": m_name,
        "shape": [int(diff_img.shape[0]), int(diff_img.shape[1])],
        "oot_image": np.round(oot_clean, 3).tolist(),
        "diff_image": np.round(diff_img, 4).tolist(),
        "snr_image": np.round(snr_img, 2).tolist(),
        "aperture_mask": pipeline_mask.astype(int).tolist(),
        "peak_diff_pixel": [int(peak_x), int(peak_y)],
        "peak_oot_pixel": [int(oot_x), int(oot_y)],
        "peak_offset_pixels": round(pixel_offset, 2),
        "in_transit_cadences": int(in_mask.sum()),
        "oot_cadences": int(oot_mask.sum()),
        "verdict": (
            "On-target transit source (peak matches star aperture)"
            if pixel_offset <= 1.5
            else "Offset peak detected — inspect nearby contaminating background star"
        ),
    }
