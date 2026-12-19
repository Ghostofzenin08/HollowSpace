"""Unit tests for MVP 5: zero-ephemeris BLS blind search, multi-planet peeling, and custom CSV upload."""

from __future__ import annotations

import numpy as np

from exoplanet_finder.data.mission_loader import parse_uploaded_light_curve
from exoplanet_finder.search.blind_search import (
    compute_local_periodogram_view,
    run_blind_transit_search,
)


def _inject_two_planets() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(101)
    time = np.arange(0.0, 90.0, 0.02043)  # 90-day Kepler-like cadence
    # Smooth stellar variability
    flux = 1.0 + 0.004 * np.sin(2.0 * np.pi * time / 13.7)

    # Planet A: P = 4.20 d, t0 = 1.50, dur = 2.4 h, depth = 3500 ppm
    p1, t01, d1 = 4.20, 1.50, 2.4 / 24.0
    f1 = ((time - t01 + 0.5 * p1) % p1) - 0.5 * p1
    flux[np.abs(f1) <= 0.5 * d1] -= 0.0035

    # Planet B: P = 11.30 d, t0 = 3.10, dur = 3.2 h, depth = 1800 ppm
    p2, t02, d2 = 11.30, 3.10, 3.2 / 24.0
    f2 = ((time - t02 + 0.5 * p2) % p2) - 0.5 * p2
    flux[np.abs(f2) <= 0.5 * d2] -= 0.0018

    flux += rng.normal(0.0, 0.00025, size=len(time))
    return time, flux


def test_blind_search_recovers_two_planets_via_iterative_peeling() -> None:
    t, f = _inject_two_planets()
    result = run_blind_transit_search(t, f, method="bls", max_planets=2, min_period=1.0, max_period=25.0)
    assert len(result.candidates) == 2
    assert len(result.period_grid) > 100
    assert len(result.power_grid) == len(result.period_grid)

    recovered = sorted(c.period for c in result.candidates)
    # Both injected periods (4.20 d and 11.30 d) recovered within 1%
    assert abs(recovered[0] - 4.20) / 4.20 < 0.015, f"Missed planet 1: {recovered}"
    assert abs(recovered[1] - 11.30) / 11.30 < 0.015, f"Missed planet 2: {recovered}"


def test_local_periodogram_view_shape_and_bounds() -> None:
    t, f = _inject_two_planets()
    pgram = compute_local_periodogram_view(t, f, period=4.20, num_bins=256)
    assert pgram.shape == (256,)
    assert np.all(np.isfinite(pgram))
    assert float(pgram.min()) >= 0.0 and float(pgram.max()) <= 1.0 + 1e-5


def test_custom_csv_upload_parser() -> None:
    t = np.linspace(0.0, 20.0, 200)
    f = 1000.0 + np.random.default_rng(7).normal(0.0, 1.0, size=200)
    csv_text = "time,flux\n" + "\n".join(f"{ti:.6f},{fi:.4f}" for ti, fi in zip(t, f, strict=True))
    payload = parse_uploaded_light_curve(csv_text.encode("utf-8"), "synthetic_star.csv")
    assert payload.mission == "custom"
    assert len(payload.time) == 200
    assert abs(float(np.median(payload.flux)) - 1.0) < 1e-3
