"""Zero-ephemeris blind transit search via Astropy BLS / TLS with iterative multi-planet peeling."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.timeseries import BoxLeastSquares

from exoplanet_finder.data.preprocessing import (
    _numpy_biweight_detrend,
    remove_asymmetric_outliers,
    remove_non_finite,
    split_on_gaps,
)

try:
    from transitleastsquares import transitleastsquares as tls_search
except ImportError:
    tls_search = None

logger = logging.getLogger(__name__)


@dataclass
class TransitCandidate:
    """Single periodic transit candidate surfaced by blind periodogram search."""

    rank: int
    period: float
    t0: float
    duration_hours: float
    depth_ppm: float
    sde: float
    snr: float
    num_transits: int


@dataclass
class BlindSearchResult:
    """Full output of blind transit search ready for 1D CNN vetting and WebGL plotting."""

    candidates: list[TransitCandidate]
    period_grid: np.ndarray
    power_grid: np.ndarray
    detrended_time: np.ndarray
    detrended_flux: np.ndarray
    trend_flux: np.ndarray
    method: str


def blind_detrend(
    time: np.ndarray,
    flux: np.ndarray,
    window_length: float = 0.75,
    gap_width: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detrend light curve without prior ephemeris using robust biweight filtering."""
    t, f = remove_non_finite(time, flux)
    t, f = remove_asymmetric_outliers(t, f, sigma_upper=4.0, sigma_lower=None)
    segments = split_on_gaps(t, f, gap_width=gap_width)

    out_t: list[np.ndarray] = []
    out_f: list[np.ndarray] = []
    out_trend: list[np.ndarray] = []

    use_lean = os.environ.get("HOLLOWSPACE_LEAN_DETREND", "0") == "1"
    wotan_flatten = None
    if not use_lean:
        try:
            from wotan import flatten as wotan_flatten
        except ImportError:
            wotan_flatten = None

    for seg_t, seg_f in segments:
        if len(seg_t) < 10:
            continue
        med = float(np.median(seg_f))
        if abs(med) < 1e-8:
            continue
        seg_norm = seg_f / med
        span = float(seg_t[-1] - seg_t[0])
        if span <= window_length:
            det = seg_norm
            trend = np.ones_like(seg_norm)
        elif wotan_flatten is not None:
            try:
                det, trend = wotan_flatten(
                    seg_t,
                    seg_norm,
                    window_length=window_length,
                    method="biweight",
                    return_trend=True,
                    edge_cutoff=0.0,
                )
            except Exception:
                det, trend = _numpy_biweight_detrend(
                    seg_t, seg_norm, np.zeros(len(seg_t), dtype=bool), window_length
                )
        else:
            det, trend = _numpy_biweight_detrend(
                seg_t, seg_norm, np.zeros(len(seg_t), dtype=bool), window_length
            )

        ok = np.isfinite(det) & np.isfinite(trend)
        if ok.any():
            out_t.append(seg_t[ok])
            out_f.append(det[ok])
            out_trend.append(trend[ok])

    if not out_t:
        med = float(np.median(f)) or 1.0
        return t, f / med, np.ones_like(f)

    return np.concatenate(out_t), np.concatenate(out_f), np.concatenate(out_trend)


def _downsample_periodogram(
    periods: np.ndarray, powers: np.ndarray, max_points: int = 700
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve sharpest peaks while downsampling periodogram for 60 FPS web rendering."""
    n = len(periods)
    if n <= max_points:
        return periods.astype(np.float32), powers.astype(np.float32)

    # Max-pool power within contiguous blocks so transit spikes are never smoothed away
    block = max(1, n // max_points)
    trimmed = (n // block) * block
    p_blocks = periods[:trimmed].reshape(-1, block)
    w_blocks = powers[:trimmed].reshape(-1, block)
    best_idx = np.argmax(w_blocks, axis=1)
    rows = np.arange(len(best_idx))
    return p_blocks[rows, best_idx].astype(np.float32), w_blocks[rows, best_idx].astype(np.float32)


def _run_bls_pass(
    time: np.ndarray,
    flux: np.ndarray,
    min_period: float,
    max_period: float,
    n_periods: int | None = None,
) -> tuple[TransitCandidate, np.ndarray, np.ndarray]:
    """Run one Astropy BoxLeastSquares pass with uniform frequency sampling and local zoom."""
    med_f = float(np.median(flux))
    mad_sigma = 1.4826 * float(np.median(np.abs(flux - med_f)))
    sigma = mad_sigma if mad_sigma > 1e-6 else max(1e-6, float(np.std(flux)))
    bls = BoxLeastSquares(time, flux, dy=np.full_like(flux, sigma))
    baseline = float(time[-1] - time[0]) if len(time) > 1 else 10.0
    if n_periods is None:
        n_periods = int(np.clip(round(baseline * 20.0), 3500, 12000))
    # Uniform frequency spacing (df = const) prevents skipping narrow short-period peaks on long baselines
    freqs = np.linspace(1.0 / max_period, 1.0 / min_period, num=n_periods)
    periods = 1.0 / freqs[::-1]
    max_dur = min(0.32, 0.35 * min_period)
    durations = np.linspace(0.035, max(0.05, max_dur), 7)

    result = bls.power(periods, durations, objective="snr")
    power = np.nan_to_num(np.asarray(result.power, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    best_i = int(np.argmax(power))
    med_pow = float(np.median(power))
    std_pow = float(np.std(power)) + 1e-8

    coarse_p = float(result.period[best_i])
    coarse_snr = float(power[best_i])

    # Local zoom refinement around the top coarse peak for sub-minute ephemeris & duration lock
    z_lo = max(0.25, coarse_p * 0.994)
    z_hi = coarse_p * 1.006
    z_periods = np.linspace(z_lo, z_hi, 250)
    z_max_dur = min(0.32, 0.35 * coarse_p)
    z_durations = np.linspace(0.03, max(0.05, z_max_dur), 9)
    z_res = bls.power(z_periods, z_durations, objective="snr")
    z_power = np.nan_to_num(np.asarray(z_res.power, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    z_i = int(np.argmax(z_power))

    if float(z_power[z_i]) >= coarse_snr:
        best_p = float(z_res.period[z_i])
        best_t0 = float(z_res.transit_time[z_i])
        best_dur_days = float(z_res.duration[z_i])
        best_depth = max(0.0, float(z_res.depth[z_i]))
        best_snr = float(z_power[z_i])
    else:
        best_p = coarse_p
        best_t0 = float(result.transit_time[best_i])
        best_dur_days = float(result.duration[best_i])
        best_depth = max(0.0, float(result.depth[best_i]))
        best_snr = coarse_snr

    sde = float((best_snr - med_pow) / std_pow)

    stats = bls.compute_stats(best_p, best_dur_days, best_t0)
    n_transits = int(np.sum(np.asarray(stats["per_transit_count"]) > 0))

    cand = TransitCandidate(
        rank=1,
        period=best_p,
        t0=best_t0,
        duration_hours=best_dur_days * 24.0,
        depth_ppm=best_depth * 1e6,
        sde=sde,
        snr=best_snr,
        num_transits=max(1, n_transits),
    )
    return cand, periods, power


def run_blind_transit_search(
    time: np.ndarray,
    flux: np.ndarray,
    method: str = "bls",
    max_planets: int = 3,
    min_period: float = 0.5,
    max_period: float | None = None,
    min_sde: float = 3.5,
    detrend_window_days: float = 0.75,
) -> BlindSearchResult:
    """Discover periodic transit candidates without prior ephemeris via iterative peeling."""
    t_det, f_det, trend = blind_detrend(time, flux, window_length=detrend_window_days)
    baseline = float(t_det[-1] - t_det[0]) if len(t_det) > 2 else 10.0
    hi_period = max_period if max_period is not None else min(45.0, max(2.0, baseline / 2.2))
    lo_period = min(min_period, hi_period * 0.5)

    # Cap cadence count for interactive BLS speed if ultra-long 2-min TESS (> 35k points)
    if len(t_det) > 35000:
        step = int(np.ceil(len(t_det) / 25000))
        t_search = t_det[::step]
        f_search = f_det[::step]
    else:
        t_search = t_det
        f_search = f_det

    used_method = "bls"
    candidates: list[TransitCandidate] = []
    first_periods = np.array([], dtype=np.float32)
    first_powers = np.array([], dtype=np.float32)

    # Optional deep TLS first pass if requested and package installed
    if method.lower() == "tls" and tls_search is not None:
        used_method = "tls"
        try:
            model = tls_search(t_search, f_search)
            res = model.power(period_min=lo_period, period_max=hi_period, show_progress_bar=False)
            cand = TransitCandidate(
                rank=1,
                period=float(res.period),
                t0=float(res.T0),
                duration_hours=float(res.duration) * 24.0,
                depth_ppm=max(0.0, 1.0 - float(res.depth)) * 1e6,
                sde=float(res.SDE),
                snr=float(res.snr),
                num_transits=int(res.transit_count),
            )
            candidates.append(cand)
            first_periods, first_powers = _downsample_periodogram(
                np.asarray(res.periods), np.asarray(res.power)
            )
        except Exception as exc:
            logger.warning("TLS failed (%s); falling back to Astropy BLS.", exc)
            used_method = "bls"

    # Iterative BLS peeling (either all passes, or passes 2..K after TLS)
    mask_keep = np.ones(len(t_search), dtype=bool)
    if candidates:
        c0 = candidates[0]
        half_p = 0.5 * c0.period
        folded = ((t_search - c0.t0 + half_p) % c0.period) - half_p
        mask_keep &= np.abs(folded) > (1.25 * (c0.duration_hours / 24.0))

    start_rank = len(candidates) + 1
    for rank in range(start_rank, max_planets + 1):
        if int(mask_keep.sum()) < 50:
            break
        pass_periods = None if rank == 1 else int(np.clip(round(baseline * 16.0), 3500, 8000))
        cand, p_grid, w_grid = _run_bls_pass(
            t_search[mask_keep],
            f_search[mask_keep],
            min_period=lo_period,
            max_period=hi_period,
            n_periods=pass_periods,
        )
        cand.rank = rank
        if rank == 1:
            first_periods, first_powers = _downsample_periodogram(p_grid, w_grid)

        if rank > 1 and cand.sde < min_sde:
            break
        candidates.append(cand)

        # Mask out detected planet transits before searching for additional planets
        half_p = 0.5 * cand.period
        folded = ((t_search - cand.t0 + half_p) % cand.period) - half_p
        mask_keep &= np.abs(folded) > (1.25 * (cand.duration_hours / 24.0))

    return BlindSearchResult(
        candidates=candidates,
        period_grid=first_periods,
        power_grid=first_powers,
        detrended_time=t_det,
        detrended_flux=f_det,
        trend_flux=trend,
        method=used_method,
    )


def compute_local_periodogram_view(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    num_bins: int = 256,
) -> np.ndarray:
    """Compute compact normalized BLS power spectrum spanning [0.45*P, 2.15*P] for alias vetting.

    Inspired by ExoMiner++'s Flux Periodogram branch (arXiv:2502.09790), exposing
    whether the true signal sits at 0.5x or 2x the candidate period (eclipsing binary harmonic).
    """
    t, f = remove_non_finite(time, flux)
    if len(t) < 40 or period <= 0.0:
        return np.zeros(num_bins, dtype=np.float32)

    if len(t) > 12000:
        step = int(np.ceil(len(t) / 12000))
        t, f = t[::step], f[::step]

    p_lo = max(0.25, 0.45 * period)
    p_hi = max(p_lo + 0.1, 2.15 * period)
    grid = np.linspace(p_lo, p_hi, num=num_bins)
    dur = min(0.15, 0.25 * p_lo)
    try:
        bls = BoxLeastSquares(t, f)
        res = bls.power(grid, [dur], objective="snr")
        power = np.nan_to_num(np.asarray(res.power, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        p_max = float(np.max(power))
        if p_max > 1e-8:
            power = power / p_max
        return power.astype(np.float32)
    except Exception:
        return np.zeros(num_bins, dtype=np.float32)


def lock_single_period_ephemeris(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    fallback_t0: float,
    fallback_duration_hours: float,
    already_detrended: bool = False,
) -> tuple[float, float, float]:
    """Refine (period, t0, duration_hours) in a narrow +/-0.6% BLS lock around a clicked peak."""
    if already_detrended:
        t_det, f_det = remove_non_finite(time, flux)
    else:
        t_det, f_det, _ = blind_detrend(time, flux)
    if len(t_det) < 30 or period <= 0.05:
        return float(period), float(fallback_t0), float(fallback_duration_hours)
    if len(t_det) > 25000:
        step = int(np.ceil(len(t_det) / 20000))
        t_s, f_s = t_det[::step], f_det[::step]
    else:
        t_s, f_s = t_det, f_det

    med_f = float(np.median(f_s))
    mad_sigma = 1.4826 * float(np.median(np.abs(f_s - med_f)))
    sigma = mad_sigma if mad_sigma > 1e-6 else max(1e-6, float(np.std(f_s)))
    bls = BoxLeastSquares(t_s, f_s, dy=np.full_like(f_s, sigma))

    p_lo = max(0.06, period * 0.994)
    p_hi = period * 1.006
    grid = np.linspace(p_lo, p_hi, 35)
    max_dur = min(0.35, 0.35 * period)
    durations = np.linspace(0.03, max(0.05, max_dur), 8)
    try:
        res = bls.power(grid, durations, objective="snr")
        power = np.nan_to_num(np.asarray(res.power, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        best_i = int(np.argmax(power))
        return (
            float(res.period[best_i]),
            float(res.transit_time[best_i]),
            float(res.duration[best_i]) * 24.0,
        )
    except Exception:
        return float(period), float(fallback_t0), float(fallback_duration_hours)


def candidate_to_dict(cand: TransitCandidate) -> dict[str, Any]:
    return {
        "rank": cand.rank,
        "period": round(cand.period, 6),
        "t0": round(cand.t0, 6),
        "duration_hours": round(cand.duration_hours, 4),
        "depth_ppm": round(cand.depth_ppm, 1),
        "sde": round(cand.sde, 2),
        "snr": round(cand.snr, 2),
        "num_transits": cand.num_transits,
    }
