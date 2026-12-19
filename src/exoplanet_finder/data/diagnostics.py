"""ExoMiner++-inspired auxiliary diagnostic channels & traffic-light physics vetting scorecard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from exoplanet_finder.data.physics_features import extract_single_view_features
from exoplanet_finder.data.preprocessing import (
    LightCurveViews,
    bin_and_aggregate,
    phase_fold_and_sort,
)
from exoplanet_finder.search.blind_search import compute_local_periodogram_view


@dataclass
class DiagnosticChannels:
    """Four ExoMiner++-validated auxiliary channels supplementing the 5 core flux views."""

    flux_trend: np.ndarray  # [301], float32
    unfolded_local: np.ndarray  # [10, 61], float32
    periodogram_view: np.ndarray  # [256], float32
    centroid_view: np.ndarray  # [2, 201], float32 (dx, dy)
    has_centroids: bool
    num_unfolded_transits: int


def extract_diagnostic_channels(
    time: np.ndarray,
    detrended_flux: np.ndarray,
    trend_flux: np.ndarray | None,
    period: float,
    t0: float,
    duration_hours: float,
    centroid_x: np.ndarray | None = None,
    centroid_y: np.ndarray | None = None,
    max_unfolded: int = 10,
    unfolded_bins: int = 61,
    trend_bins: int = 301,
    periodogram_bins: int = 256,
    local_bins: int = 201,
) -> DiagnosticChannels:
    """Compute Flux Trend, Unfolded Local Stack, Local Periodogram, and Centroid Motion views."""
    duration_days = max(1e-4, float(duration_hours) / 24.0)
    half_p = 0.5 * period
    local_min = max(-half_p, -4.0 * duration_days)
    local_max = min(half_p, 4.0 * duration_days)
    local_bw = min(0.16 * duration_days, (local_max - local_min) / max(local_bins / 4.0, 1.0))

    # 1. Flux Trend (301 bins across time baseline, z-normalized)
    if trend_flux is not None and len(trend_flux) >= 10:
        t_norm = np.linspace(0.0, 1.0, len(trend_flux))
        grid = np.linspace(0.0, 1.0, trend_bins)
        interp_trend = np.interp(grid, t_norm, np.nan_to_num(trend_flux, nan=1.0))
        tr_med = float(np.median(interp_trend))
        tr_std = float(np.std(interp_trend)) + 1e-6
        flux_trend = np.clip((interp_trend - tr_med) / tr_std, -5.0, 5.0).astype(np.float32)
    else:
        flux_trend = np.zeros(trend_bins, dtype=np.float32)

    # 2. Unfolded Local Flux ([max_unfolded, unfolded_bins]) — catches single-transit glitches
    unfolded = np.zeros((max_unfolded, unfolded_bins), dtype=np.float32)
    orbit_idx = np.round((time - t0) / period).astype(np.int64)
    unique_orbits = np.unique(orbit_idx)
    collected = 0
    global_med = float(np.median(detrended_flux)) if len(detrended_flux) else 1.0
    global_mad = 1.4826 * float(np.median(np.abs(detrended_flux - global_med))) + 1e-6

    for orb in unique_orbits:
        if collected >= max_unfolded:
            break
        center_t = t0 + float(orb) * period
        m = (time >= center_t + local_min) & (time <= center_t + local_max)
        if int(m.sum()) < 5:
            continue
        rel_t = time[m] - center_t
        rel_f = (detrended_flux[m] - global_med) / max(global_mad * 5.0, 1e-4)
        order = np.argsort(rel_t)
        binned = bin_and_aggregate(
            rel_t[order],
            rel_f[order],
            x_min=local_min,
            x_max=local_max,
            num_bins=unfolded_bins,
        )
        unfolded[collected] = np.clip(binned, -5.0, 5.0).astype(np.float32)
        collected += 1

    # 3. Local BLS Periodogram [0.45*P, 2.15*P] (256 bins)
    pgram = compute_local_periodogram_view(time, detrended_flux, period=period, num_bins=periodogram_bins)

    # 4. Phase-Folded Centroid Offset [2, 201] (dx, dy)
    centroid_view = np.zeros((2, local_bins), dtype=np.float32)
    has_centroids = (
        centroid_x is not None
        and centroid_y is not None
        and len(centroid_x) == len(time)
        and len(centroid_y) == len(time)
    )
    if has_centroids and centroid_x is not None and centroid_y is not None:
        for ch_idx, c_arr in enumerate([centroid_x, centroid_y]):
            ft, fc = phase_fold_and_sort(time, c_arr, period=period, t0=t0)
            binned_c = bin_and_aggregate(
                ft, fc, x_min=local_min, x_max=local_max, num_bins=local_bins, bin_width=local_bw
            )
            c_med = float(np.median(binned_c))
            c_mad = 1.4826 * float(np.median(np.abs(binned_c - c_med))) + 1e-5
            centroid_view[ch_idx] = np.clip((binned_c - c_med) / c_mad, -8.0, 8.0).astype(np.float32)

    return DiagnosticChannels(
        flux_trend=flux_trend,
        unfolded_local=unfolded,
        periodogram_view=pgram,
        centroid_view=centroid_view,
        has_centroids=has_centroids,
        num_unfolded_transits=collected,
    )


def build_traffic_light_scorecard(
    views: LightCurveViews,
    diag: DiagnosticChannels | None = None,
) -> list[dict[str, Any]]:
    """Compute human-interpretable astrophysical vetting checks (pass / warn / fail / na)."""
    feats = extract_single_view_features(
        views.global_view,
        views.local_view,
        views.odd_view,
        views.even_view,
        views.secondary_view,
    )
    checks: list[dict[str, Any]] = []

    # 1. Transit Geometry (U-shape vs V-shape)
    u_ratio = feats["local_u_shape_ratio"]
    if u_ratio >= 0.40:
        st_geo, note_geo = "pass", "Flat-bottomed U-shaped dip consistent with a planetary transit."
    elif u_ratio >= 0.22:
        st_geo, note_geo = "warn", "Moderately rounded/grazing profile; inspect impact parameter."
    else:
        st_geo, note_geo = "fail", "Sharp V-shaped dip often indicative of a grazing eclipsing binary."
    checks.append(
        {
            "id": "transit_shape",
            "label": "Transit Geometry (U vs. V Shape)",
            "status": st_geo,
            "value": f"Boxiness {u_ratio:.2f}",
            "detail": note_geo,
        }
    )

    # 2. Odd / Even Depth Consistency
    oe_diff = feats.get("odd_even_depth_diff", 0.0)
    if oe_diff <= 0.25:
        st_oe, note_oe = "pass", "Odd and even transit depths agree within expected noise."
    elif oe_diff <= 0.45:
        st_oe, note_oe = "warn", "Noticeable odd/even depth offset; check double-period alias."
    else:
        st_oe, note_oe = "fail", "Large odd/even depth mismatch — classic eclipsing binary signature."
    checks.append(
        {
            "id": "odd_even",
            "label": "Odd / Even Depth Match",
            "status": st_oe,
            "value": f"ΔDepth {oe_diff:.2f}",
            "detail": note_oe,
        }
    )

    # 3. Secondary Eclipse Check (Global + Phase 0.5)
    sec_snr = max(feats.get("secondary_view_snr", 0.0), feats.get("global_sec_snr", 0.0))
    sec_depth = max(feats.get("secondary_view_depth", 0.0), feats.get("global_sec_depth", 0.0))
    if sec_depth < 0.28 and sec_snr < 3.5:
        st_sec, note_sec = "pass", "No significant secondary stellar occultation detected."
    elif sec_depth < 0.45:
        st_sec, note_sec = "warn", "Mild out-of-transit dip detected; inspect eccentric phases."
    else:
        st_sec, note_sec = "fail", "Strong secondary eclipse detected — eclipsing binary indicator."
    checks.append(
        {
            "id": "secondary_eclipse",
            "label": "Secondary Eclipse Clear",
            "status": st_sec,
            "value": f"Depth {sec_depth:.2f} (SNR {sec_snr:.1f})",
            "detail": note_sec,
        }
    )

    # 4. Centroid Offset Check (On-Target vs Background EB)
    if diag is not None and diag.has_centroids:
        center = diag.centroid_view.shape[1] // 2
        in_tr_shift = float(
            np.sqrt(
                np.mean(diag.centroid_view[0, center - 12 : center + 13]) ** 2
                + np.mean(diag.centroid_view[1, center - 12 : center + 13]) ** 2
            )
        )
        if in_tr_shift < 2.2:
            st_c, note_c = "pass", "In-transit photocenter stays aligned with target star."
        elif in_tr_shift < 4.0:
            st_c, note_c = "warn", "Moderate centroid motion; inspect nearby Gaia stars."
        else:
            st_c, note_c = "fail", "Significant in-transit centroid shift — likely background EB."
        checks.append(
            {
                "id": "centroid_offset",
                "label": "On-Target Centroid Motion",
                "status": st_c,
                "value": f"{in_tr_shift:.2f}σ shift",
                "detail": note_c,
            }
        )
    else:
        checks.append(
            {
                "id": "centroid_offset",
                "label": "On-Target Centroid Motion",
                "status": "na",
                "value": "Unavailable",
                "detail": "Flux-only input (no MOM_CENTR1/2 centroid telemetry).",
            }
        )

    # 5. Multi-Transit Unfolded Consistency
    if diag is not None and diag.num_unfolded_transits >= 2:
        tr_rows = diag.unfolded_local[: diag.num_unfolded_transits]
        mid = tr_rows.shape[1] // 2
        depths = -np.min(tr_rows[:, mid - 5 : mid + 6], axis=1)
        max_d = float(np.max(depths))
        med_d = float(np.median(depths))
        dominance = max_d / max(med_d, 1e-4)
        if dominance < 2.8:
            st_u, note_u = "pass", f"Consistent dips observed across {diag.num_unfolded_transits} individual orbits."
        elif dominance < 4.5:
            st_u, note_u = "warn", "Some orbit-to-orbit depth variation observed."
        else:
            st_u, note_u = "fail", "Signal dominated by a single anomalous event / outlier."
        checks.append(
            {
                "id": "unfolded_consistency",
                "label": "Multi-Transit Consistency",
                "status": st_u,
                "value": f"{diag.num_unfolded_transits} orbits checked",
                "detail": note_u,
            }
        )
    else:
        checks.append(
            {
                "id": "unfolded_consistency",
                "label": "Multi-Transit Consistency",
                "status": "na",
                "value": "Pre-folded view",
                "detail": "Requires raw unbinned cadences to inspect individual transits.",
            }
        )

    # 6. Periodogram Alias Check
    if diag is not None and float(np.max(diag.periodogram_view)) > 0.0:
        # Period grid spans [0.45*P, 2.15*P]; 1.0*P sits near index ~32% of 256
        n_pg = len(diag.periodogram_view)
        idx_1x = int(round((1.0 - 0.45) / (2.15 - 0.45) * (n_pg - 1)))
        idx_2x = int(round((2.0 - 0.45) / (2.15 - 0.45) * (n_pg - 1)))
        p1 = float(np.max(diag.periodogram_view[max(0, idx_1x - 8) : min(n_pg, idx_1x + 9)]))
        p2 = float(np.max(diag.periodogram_view[max(0, idx_2x - 8) : min(n_pg, idx_2x + 9)]))
        if p1 >= 0.85 * p2:
            st_p, note_p = "pass", "Primary orbital period dominates over 2× harmonic alias."
        else:
            st_p, note_p = "warn", "2× period harmonic stronger than 1× — verify true orbital period."
        checks.append(
            {
                "id": "period_alias",
                "label": "Periodogram Harmonic Check",
                "status": st_p,
                "value": f"1×/2× ratio {p1 / max(p2, 1e-4):.2f}",
                "detail": note_p,
            }
        )
    else:
        checks.append(
            {
                "id": "period_alias",
                "label": "Periodogram Harmonic Check",
                "status": "na",
                "value": "Not run",
                "detail": "Run blind search or live star analysis to inspect period aliases.",
            }
        )

    return checks
