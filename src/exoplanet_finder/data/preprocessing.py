"""Astrophysical light-curve preprocessing: detrending, phase folding, and multi-view binning.

Implements Shallue & Vanderburg (2018) exact Global (2001) & Local (201) median-binned views,
modernized with Wotan Tukey's biweight transit-masked detrending (Hippke et al., 2019),
and extended with Odd/Even transit views and Secondary Eclipse views (ExoMiner-inspired)
to expose eclipsing-binary false positives.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

logger = logging.getLogger(__name__)


@dataclass
class LightCurveViews:
    """Fixed-length normalized 1D tensor views for a single Threshold Crossing Event."""

    global_view: np.ndarray  # shape (2001,), float32
    local_view: np.ndarray  # shape (201,), float32
    odd_view: np.ndarray  # shape (201,), float32
    even_view: np.ndarray  # shape (201,), float32
    secondary_view: np.ndarray  # shape (201,), float32
    detrended_time: np.ndarray | None = None
    detrended_flux: np.ndarray | None = None
    detrended_trend: np.ndarray | None = None


def remove_non_finite(time: np.ndarray, flux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop NaN/Inf timestamps or fluxes and sort by ascending time."""
    t = np.asarray(time, dtype=np.float64)
    f = np.asarray(flux, dtype=np.float64)
    mask = np.isfinite(t) & np.isfinite(f)
    t, f = t[mask], f[mask]
    order = np.argsort(t)
    return t[order], f[order]


def remove_asymmetric_outliers(
    time: np.ndarray,
    flux: np.ndarray,
    sigma_upper: float = 4.0,
    sigma_lower: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip upward flares/cosmic rays aggressively while preserving deep downward eclipses."""
    if len(flux) < 10:
        return time, flux
    med = float(np.median(flux))
    mad = float(np.median(np.abs(flux - med)))
    sigma = 1.4826 * mad
    if sigma <= 0.0:
        return time, flux
    upper = med + sigma_upper * sigma
    keep = flux <= upper
    if sigma_lower is not None:
        keep = keep & (flux >= (med - sigma_lower * sigma))
    return time[keep], flux[keep]


def split_on_gaps(
    time: np.ndarray, flux: np.ndarray, gap_width: float = 0.75
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a light curve into contiguous segments separated by gaps >= gap_width days."""
    if len(time) == 0:
        return []
    dt = np.diff(time)
    break_indices = np.where(dt >= gap_width)[0] + 1
    t_segs = np.split(time, break_indices)
    f_segs = np.split(flux, break_indices)
    return [(ts, fs) for ts, fs in zip(t_segs, f_segs, strict=True) if len(ts) > 0]


def create_transit_mask(
    time: np.ndarray,
    period: float,
    t0: float,
    duration_days: float,
    half_factor: float = 0.75,
) -> np.ndarray:
    """Return boolean mask (True = in transit) for transit-masked detrending."""
    half_p = 0.5 * period
    folded = ((time - t0 + half_p) % period) - half_p
    return np.abs(folded) <= (half_factor * duration_days)


def detrend_light_curve(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration_days: float,
    method: str = "biweight",
    gap_width: float = 0.75,
    min_window_days: float = 0.5,
    window_duration_factor: float = 3.0,
    transit_mask_half_factor: float = 0.75,
    return_trend: bool = False,
) -> tuple[np.ndarray, ...]:
    """Remove stellar variability per gap-split segment while masking transits."""
    time, flux = remove_non_finite(time, flux)
    if len(time) < 10:
        if return_trend:
            return time, flux, np.ones_like(flux)
        return time, flux

    window_length = max(min_window_days, window_duration_factor * duration_days)
    segments = split_on_gaps(time, flux, gap_width=gap_width)

    use_lean = os.environ.get("HOLLOWSPACE_LEAN_DETREND", "0") == "1" or method == "savgol"
    wotan_flatten = None
    if not use_lean and method in {"biweight", "rspline", "hspline", "median"}:
        try:
            from wotan import flatten as wotan_flatten
        except ImportError:
            wotan_flatten = None

    out_time: list[np.ndarray] = []
    out_flux: list[np.ndarray] = []
    out_trend: list[np.ndarray] = []

    for seg_t, seg_f in segments:
        if len(seg_t) < 5:
            continue
        seg_span = float(seg_t[-1] - seg_t[0])
        seg_med = float(np.median(seg_f))
        if seg_med == 0.0:
            continue

        # Normalize segment baseline near 1.0 before detrending
        seg_f_norm = seg_f / seg_med
        t_mask = create_transit_mask(
            seg_t, period, t0, duration_days, half_factor=transit_mask_half_factor
        )

        # Ensure enough out-of-transit points remain to estimate a trend
        if seg_span <= window_length or int((~t_mask).sum()) < 10:
            out_t_baseline = float(np.median(seg_f_norm[~t_mask])) if (~t_mask).any() else 1.0
            base = out_t_baseline if out_t_baseline != 0 else 1.0
            detrended = seg_f_norm / base
            trend = np.full_like(seg_f_norm, base)
        elif wotan_flatten is not None:
            try:
                detrended, trend = wotan_flatten(
                    seg_t,
                    seg_f_norm,
                    window_length=window_length,
                    method=method,
                    mask=t_mask,
                    return_trend=True,
                    edge_cutoff=0.0,
                )
            except Exception:
                detrended, trend = _numpy_biweight_detrend(seg_t, seg_f_norm, t_mask, window_length)
        else:
            detrended, trend = _numpy_biweight_detrend(seg_t, seg_f_norm, t_mask, window_length)

        valid = np.isfinite(detrended) & np.isfinite(trend)
        if valid.any():
            out_time.append(seg_t[valid])
            out_flux.append(detrended[valid])
            out_trend.append(trend[valid])

    if not out_time:
        med = float(np.median(flux)) or 1.0
        if return_trend:
            return time, flux / med, np.ones_like(flux)
        return time, flux / med
    t_cat = np.concatenate(out_time)
    f_cat = np.concatenate(out_flux)
    if return_trend:
        return t_cat, f_cat, np.concatenate(out_trend)
    return t_cat, f_cat


def _numpy_biweight_detrend(
    seg_t: np.ndarray,
    seg_f: np.ndarray,
    t_mask: np.ndarray,
    window_length: float,
    c: float = 5.0,
    n_iter: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-Numba strided Tukey's biweight detrending matching Wotan accuracy at ~0 MB overhead."""
    t_oot = seg_t[~t_mask]
    f_oot = seg_f[~t_mask]
    if len(t_oot) < 10:
        return _savgol_fallback(seg_t, seg_f, t_mask, window_length)

    step = max(0.04, window_length / 10.0)
    grid = np.arange(seg_t[0], seg_t[-1] + 0.5 * step, step)
    half_w = 0.5 * window_length
    lo = np.searchsorted(t_oot, grid - half_w, side="left")
    hi = np.searchsorted(t_oot, grid + half_w, side="right")

    vals = np.full(len(grid), np.nan, dtype=np.float64)
    for k in range(len(grid)):
        w_f = f_oot[lo[k] : hi[k]]
        if len(w_f) == 0:
            continue
        loc = float(np.median(w_f))
        mad = float(np.median(np.abs(w_f - loc)))
        scale = c * 1.4826 * mad
        if scale > 1e-10:
            for _ in range(n_iter):
                u = (w_f - loc) / scale
                m = np.abs(u) < 1.0
                if not m.any():
                    break
                wt = (1.0 - u[m] ** 2) ** 2
                wsum = float(np.sum(wt))
                if wsum > 1e-12:
                    loc = float(np.sum(wt * w_f[m]) / wsum)
        vals[k] = loc

    ok = np.isfinite(vals)
    if not ok.any():
        return _savgol_fallback(seg_t, seg_f, t_mask, window_length)
    trend = np.interp(seg_t, grid[ok], vals[ok])
    trend = np.where(np.abs(trend) < 1e-8, 1.0, trend)
    return seg_f / trend, trend


def _savgol_fallback(
    seg_t: np.ndarray, seg_f: np.ndarray, t_mask: np.ndarray, window_length: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fast, zero-JIT transit-masked Savitzky-Golay detrending."""
    dt = float(np.median(np.diff(seg_t))) if len(seg_t) > 1 else 0.0204
    win_pts = max(5, int(round(window_length / max(dt, 1e-4))))
    if win_pts % 2 == 0:
        win_pts += 1
    win_pts = min(win_pts, len(seg_f) if len(seg_f) % 2 == 1 else len(seg_f) - 1)
    if win_pts < 5:
        return seg_f, np.ones_like(seg_f)
    interp_f = seg_f.copy()
    if t_mask.any() and (~t_mask).sum() >= 2:
        interp_f[t_mask] = np.interp(seg_t[t_mask], seg_t[~t_mask], seg_f[~t_mask])
    trend = savgol_filter(interp_f, window_length=win_pts, polyorder=2)
    trend = np.where(np.abs(trend) < 1e-8, 1.0, trend)
    return seg_f / trend, trend


def phase_fold_and_sort(
    time: np.ndarray, flux: np.ndarray, period: float, t0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Phase-fold timestamps into [-period/2, period/2) centered at t0 and sort ascending."""
    half_p = 0.5 * period
    folded = ((time - t0 + half_p) % period) - half_p
    order = np.argsort(folded)
    return folded[order], flux[order]


def bin_and_aggregate(
    x: np.ndarray,
    y: np.ndarray,
    x_min: float,
    x_max: float,
    num_bins: int,
    bin_width: float | None = None,
) -> np.ndarray:
    """Deterministic sliding/non-overlapping median binning matching AstroNet semantics.

    Unlike Lightkurve's tutorial `bin(time_bin_size=...)`, this always returns an
    exact length `num_bins` array using `np.median`, filling empty bins with the
    global median of `y`.
    """
    if num_bins <= 0:
        raise ValueError("num_bins must be positive.")
    if len(x) == 0 or len(y) == 0:
        return np.zeros(num_bins, dtype=np.float64)

    spacing = (x_max - x_min) / float(num_bins)
    width = spacing if bin_width is None else float(bin_width)
    half_w = 0.5 * width

    # Centers spanning [x_min + spacing/2, x_max - spacing/2]
    centers = x_min + (np.arange(num_bins, dtype=np.float64) + 0.5) * spacing
    left_edges = centers - half_w
    right_edges = centers + half_w

    left_idx = np.searchsorted(x, left_edges, side="left")
    right_idx = np.searchsorted(x, right_edges, side="right")

    fallback = float(np.nanmedian(y)) if np.isfinite(y).any() else 0.0
    binned = np.full(num_bins, fallback, dtype=np.float64)

    for i in range(num_bins):
        lo = int(left_idx[i])
        hi = int(right_idx[i])
        if hi > lo:
            binned[i] = float(np.median(y[lo:hi]))
    return binned


def normalize_view(
    view: np.ndarray,
    ref_median: float | None = None,
    ref_scale: float | None = None,
    eps: float = 1e-8,
    clip_abs: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Shift median to 0 and scale minimum dip to -1 (AstroNet convention)."""
    arr = np.asarray(view, dtype=np.float64)
    med = float(np.median(arr)) if ref_median is None else float(ref_median)
    shifted = arr - med
    if ref_scale is None:
        scale = float(np.abs(np.min(shifted)))
        if scale < eps:
            scale = 1.0
    else:
        scale = float(ref_scale) if float(ref_scale) >= eps else 1.0
    normed = shifted / scale
    if clip_abs is not None:
        normed = np.clip(normed, -clip_abs, clip_abs)
    return normed.astype(np.float32), med, scale


def generate_views(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration_hours: float,
    detrend: bool = True,
    detrend_method: str = "biweight",
    global_num_bins: int = 2001,
    local_num_bins: int = 201,
    local_half_width_durations: float = 4.0,
    local_bin_width_durations: float = 0.16,
    outlier_sigma_upper: float = 4.0,
    outlier_sigma_lower: float | None = None,
    gap_width: float = 0.75,
    norm_eps: float = 1e-8,
    return_detrended: bool = False,
) -> LightCurveViews:
    """Compute normalized Global, Local, Odd, Even, and Secondary views for a TCE."""
    duration_days = float(duration_hours) / 24.0
    if period <= 0 or duration_days <= 0:
        raise ValueError(f"Invalid ephemeris: period={period}, duration_hours={duration_hours}")

    t_clean, f_clean = remove_non_finite(time, flux)
    t_trend: np.ndarray | None = None
    if detrend:
        t_clean, f_clean = remove_asymmetric_outliers(
            t_clean, f_clean, sigma_upper=outlier_sigma_upper, sigma_lower=outlier_sigma_lower
        )
        t_det, f_det, t_trend = detrend_light_curve(
            t_clean,
            f_clean,
            period=period,
            t0=t0,
            duration_days=duration_days,
            method=detrend_method,
            gap_width=gap_width,
            return_trend=True,
        )
    else:
        t_det, f_det = t_clean, f_clean

    half_p = 0.5 * period
    folded_t, folded_f = phase_fold_and_sort(t_det, f_det, period=period, t0=t0)

    # 1. Global View: full orbital phase [-P/2, P/2), 2001 bins
    global_raw = bin_and_aggregate(
        folded_t,
        folded_f,
        x_min=-half_p,
        x_max=half_p,
        num_bins=global_num_bins,
        bin_width=period / float(global_num_bins),
    )
    global_view, _, _ = normalize_view(global_raw, eps=norm_eps)

    # 2. Local View: zoomed primary transit [-4D, +4D] clamped to [-P/2, P/2), 201 bins
    local_min = max(-half_p, -local_half_width_durations * duration_days)
    local_max = min(half_p, local_half_width_durations * duration_days)
    local_bin_width = min(
        local_bin_width_durations * duration_days,
        (local_max - local_min) / max(local_num_bins / 4.0, 1.0),
    )
    local_raw = bin_and_aggregate(
        folded_t,
        folded_f,
        x_min=local_min,
        x_max=local_max,
        num_bins=local_num_bins,
        bin_width=local_bin_width,
    )
    local_view, local_med, local_scale = normalize_view(local_raw, eps=norm_eps)

    # 3. Odd & Even Local Views: JOINTLY normalized by combined local median & scale
    # so odd-vs-even transit depth differences (eclipsing binary signature!) are preserved.
    orbit_idx = np.round((t_det - t0) / period).astype(np.int64)
    odd_mask = (orbit_idx % 2) != 0
    even_mask = ~odd_mask

    if odd_mask.any():
        odd_t, odd_f = phase_fold_and_sort(t_det[odd_mask], f_det[odd_mask], period=period, t0=t0)
        odd_raw = bin_and_aggregate(
            odd_t, odd_f, x_min=local_min, x_max=local_max, num_bins=local_num_bins, bin_width=local_bin_width
        )
    else:
        odd_raw = local_raw.copy()

    if even_mask.any():
        even_t, even_f = phase_fold_and_sort(t_det[even_mask], f_det[even_mask], period=period, t0=t0)
        even_raw = bin_and_aggregate(
            even_t, even_f, x_min=local_min, x_max=local_max, num_bins=local_num_bins, bin_width=local_bin_width
        )
    else:
        even_raw = local_raw.copy()

    odd_view, _, _ = normalize_view(
        odd_raw, ref_median=local_med, ref_scale=local_scale, eps=norm_eps, clip_abs=5.0
    )
    even_view, _, _ = normalize_view(
        even_raw, ref_median=local_med, ref_scale=local_scale, eps=norm_eps, clip_abs=5.0
    )

    # 4. Secondary Eclipse View: centered at orbital phase +0.5, scaled by primary transit depth
    sec_t, sec_f = phase_fold_and_sort(t_det, f_det, period=period, t0=t0 + half_p)
    sec_raw = bin_and_aggregate(
        sec_t, sec_f, x_min=local_min, x_max=local_max, num_bins=local_num_bins, bin_width=local_bin_width
    )
    sec_med = float(np.median(sec_raw))
    secondary_view, _, _ = normalize_view(
        sec_raw, ref_median=sec_med, ref_scale=local_scale, eps=norm_eps, clip_abs=5.0
    )

    return LightCurveViews(
        global_view=global_view,
        local_view=local_view,
        odd_view=odd_view,
        even_view=even_view,
        secondary_view=secondary_view,
        detrended_time=t_det if return_detrended else None,
        detrended_flux=f_det if return_detrended else None,
        detrended_trend=t_trend if return_detrended else None,
    )
