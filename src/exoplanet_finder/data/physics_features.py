"""Non-leaking physics & morphology features computed strictly from binned light-curve views.

Used for the Phase 3 tabular LightGBM baseline (zero NASA disposition/vetting metadata).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


def _circular_boxcar_mean(arr: np.ndarray, width: int) -> np.ndarray:
    """Periodic boxcar moving average across orbital phase [-0.5, +0.5)."""
    w = max(1, int(width))
    if w <= 1 or len(arr) < w:
        return arr.copy()
    pad_left = w // 2
    pad_right = w - 1 - pad_left
    padded = np.concatenate([arr[-pad_left:], arr, arr[:pad_right]]) if pad_left > 0 else np.concatenate([arr, arr[:pad_right]])
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(padded, kernel, mode="valid")


def extract_single_view_features(
    global_view: np.ndarray,
    local_view: np.ndarray,
    odd_view: np.ndarray | None = None,
    even_view: np.ndarray | None = None,
    secondary_view: np.ndarray | None = None,
    transit_duration_phase: float | None = None,
) -> dict[str, float]:
    """Compute clean photometric morphology indicators directly from normalized 1D views."""
    g = np.asarray(global_view, dtype=np.float64)
    loc = np.asarray(local_view, dtype=np.float64)

    n_loc = len(loc)
    center = n_loc // 2
    in_transit = loc[center - 15 : center + 16]
    left_wing = loc[: center - 45]
    right_wing = loc[center + 46 :]
    oot_local = np.concatenate([left_wing, right_wing])

    oot_std = float(np.std(oot_local)) + 1e-6
    primary_depth = float(-np.min(in_transit))
    in_transit_mean = float(-np.mean(in_transit))

    # Boxiness (U-shape vs V-shape): planets have wider flat bottoms than grazing binaries
    half_depth_thresh = -0.5 * primary_depth
    q80_depth_thresh = -0.8 * primary_depth
    fwhm_bins = float(np.sum(loc <= half_depth_thresh))
    flat_bottom_bins = float(np.sum(loc <= q80_depth_thresh))
    u_shape_ratio = flat_bottom_bins / max(fwhm_bins, 1.0)

    # Symmetry around transit center
    left_half = loc[:center][::-1]
    right_half = loc[center + 1 : center + 1 + len(left_half)]
    symmetry_l1 = float(np.mean(np.abs(left_half[: len(right_half)] - right_half)))

    # Global out-of-primary dips (detects secondary eclipses at 0.5 or eccentric phases)
    n_g = len(g)
    g_center = n_g // 2
    dur_phase = float(transit_duration_phase) if transit_duration_phase and transit_duration_phase > 0.0 else 0.02
    primary_half_phase = max(0.08, 1.5 * dur_phase)
    phase_grid = (np.arange(n_g, dtype=np.float64) + 0.5) / float(n_g) - 0.5
    g_mask = np.abs(phase_grid) > primary_half_phase
    if int(g_mask.sum()) < 20:
        g_mask = np.ones(n_g, dtype=bool)
        g_mask[max(0, g_center - 40) : min(n_g, g_center + 41)] = False

    g_oot = g[g_mask]
    g_oot_med = float(np.median(g_oot))
    g_oot_mad = 1.4826 * float(np.median(np.abs(g_oot - g_oot_med)))
    g_oot_std = float(np.std(g_oot)) + 1e-6
    g_oot_robust_sigma = g_oot_mad if g_oot_mad > 1e-6 else g_oot_std
    g_oot_min = float(np.min(g_oot))
    g_oot_max = float(np.max(g_oot))

    # Duration-matched circular boxcar scan suppresses single-bin spikes while catching eccentric eclipses
    box_w = int(np.clip(round(0.5 * dur_phase * n_g), 5, 61))
    if box_w % 2 == 0:
        box_w += 1
    g_smooth = _circular_boxcar_mean(g, box_w)
    g_smooth_oot = g_smooth[g_mask]
    sm_med = float(np.median(g_smooth_oot))
    sm_mad = 1.4826 * float(np.median(np.abs(g_smooth_oot - sm_med)))
    sm_sigma = sm_mad if sm_mad > 1e-6 else (float(np.std(g_smooth_oot)) + 1e-6)
    oot_indices = np.where(g_mask)[0]
    min_rel = int(np.argmin(g_smooth_oot))
    min_abs_idx = int(oot_indices[min_rel])
    global_oot_boxcar_depth = max(0.0, float(-g_smooth[min_abs_idx]))
    global_oot_boxcar_snr = float(global_oot_boxcar_depth / max(sm_sigma, 1e-6))
    # Map phase into [0, 1) so +0.5 and -0.5 collapse cleanly near 0.5
    raw_phase = float(phase_grid[min_abs_idx])
    global_oot_peak_phase = float(raw_phase if raw_phase >= 0.0 else raw_phase + 1.0)

    # Secondary region at phase +/- 0.5 (edges of global_view: first/last 5% of bins)
    edge_n = max(10, n_g // 20)
    g_sec_region = np.concatenate([g[:edge_n], g[-edge_n:]])
    global_sec_depth = float(-np.min(g_sec_region))
    global_sec_snr = global_sec_depth / g_oot_robust_sigma

    feats: dict[str, float] = {
        "local_primary_depth": primary_depth,
        "local_in_transit_mean": in_transit_mean,
        "local_oot_std": oot_std,
        "local_snr": primary_depth / oot_std,
        "local_fwhm_bins": fwhm_bins,
        "local_u_shape_ratio": u_shape_ratio,
        "local_symmetry_l1": symmetry_l1,
        "local_skew": float(skew(loc)),
        "local_kurtosis": float(kurtosis(loc)),
        "global_oot_std": g_oot_std,
        "global_oot_min": g_oot_min,
        "global_oot_max": g_oot_max,
        "global_sec_depth": global_sec_depth,
        "global_sec_snr": global_sec_snr,
        "global_oot_boxcar_depth": global_oot_boxcar_depth,
        "global_oot_boxcar_snr": global_oot_boxcar_snr,
        "global_oot_peak_phase": global_oot_peak_phase,
        "global_skew": float(skew(g)),
        "global_kurtosis": float(kurtosis(g)),
    }

    if odd_view is not None and even_view is not None:
        odd = np.asarray(odd_view, dtype=np.float64)
        even = np.asarray(even_view, dtype=np.float64)
        odd_depth = float(-np.min(odd[center - 15 : center + 16]))
        even_depth = float(-np.min(even[center - 15 : center + 16]))
        feats["odd_even_depth_diff"] = abs(odd_depth - even_depth)
        feats["odd_even_depth_ratio"] = min(odd_depth, even_depth) / max(max(odd_depth, even_depth), 1e-6)
        feats["odd_even_l1_diff"] = float(np.mean(np.abs(odd - even)))

    if secondary_view is not None:
        sec = np.asarray(secondary_view, dtype=np.float64)
        sec_in = sec[center - 15 : center + 16]
        sec_oot = np.concatenate([sec[: center - 45], sec[center + 46 :]])
        sec_med = float(np.median(sec_oot)) if len(sec_oot) else 0.0
        sec_mad = 1.4826 * float(np.median(np.abs(sec_oot - sec_med))) if len(sec_oot) else 0.0
        sec_std = sec_mad if sec_mad > 1e-6 else (float(np.std(sec_oot)) + 1e-6)
        sec_depth = max(0.0, float(-np.min(sec_in)))
        feats["secondary_view_depth"] = sec_depth
        feats["secondary_view_snr"] = sec_depth / max(sec_std, 1e-6)

    return feats


def extract_feature_matrix(
    global_views: np.ndarray,
    local_views: np.ndarray,
    odd_views: np.ndarray | None = None,
    even_views: np.ndarray | None = None,
    secondary_views: np.ndarray | None = None,
    transit_durations_phase: np.ndarray | None = None,
) -> pd.DataFrame:
    """Extract clean light-curve physics feature table for a batch of TCEs."""
    rows = []
    for i in range(len(global_views)):
        rows.append(
            extract_single_view_features(
                global_views[i],
                local_views[i],
                odd_view=odd_views[i] if odd_views is not None else None,
                even_view=even_views[i] if even_views is not None else None,
                secondary_view=secondary_views[i] if secondary_views is not None else None,
                transit_duration_phase=(
                    float(transit_durations_phase[i]) if transit_durations_phase is not None else None
                ),
            )
        )
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df
