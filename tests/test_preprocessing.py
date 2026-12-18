"""Unit tests for astrophysical signal processing, multi-view binning, and TFRecord parsing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from exoplanet_finder.data.physics_features import extract_single_view_features
from exoplanet_finder.data.preprocessing import generate_views
from exoplanet_finder.data.tfrecord_converter import (
    encode_simple_tf_example,
    iter_tfrecord,
    write_tfrecord,
)


def _simulate_light_curve(
    period: float = 5.0,
    t0: float = 2.0,
    duration_hours: float = 3.0,
    depth_odd: float = 0.005,
    depth_even: float = 0.005,
    secondary_depth: float = 0.0,
    n_days: float = 120.0,
    noise_ppm: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    # Kepler 29.4-min long cadence (~0.02043 days)
    time = np.arange(0.0, n_days, 0.02043)
    # Inject a realistic 2-day data gap
    time = time[(time < 55.0) | (time > 57.5)]
    # Smooth stellar variability trend
    trend = 10000.0 * (1.0 + 0.008 * np.sin(2.0 * np.pi * time / 18.0))
    flux = trend.copy()

    dur_days = duration_hours / 24.0
    half_p = 0.5 * period
    folded = ((time - t0 + half_p) % period) - half_p
    orbit_idx = np.round((time - t0) / period).astype(np.int64)

    in_odd = (np.abs(folded) <= 0.5 * dur_days) & ((orbit_idx % 2) != 0)
    in_even = (np.abs(folded) <= 0.5 * dur_days) & ((orbit_idx % 2) == 0)
    flux[in_odd] *= 1.0 - depth_odd
    flux[in_even] *= 1.0 - depth_even

    if secondary_depth > 0.0:
        sec_folded = ((time - (t0 + half_p) + half_p) % period) - half_p
        in_sec = np.abs(sec_folded) <= 0.5 * dur_days
        flux[in_sec] *= 1.0 - secondary_depth

    flux += rng.normal(0.0, 10000.0 * noise_ppm * 1e-6, size=len(time))
    return time, flux


def test_planet_transit_views_exact_shapes_and_normalization() -> None:
    t, f = _simulate_light_curve(depth_odd=0.004, depth_even=0.004, secondary_depth=0.0)
    views = generate_views(t, f, period=5.0, t0=2.0, duration_hours=3.0, detrend=True)

    assert views.global_view.shape == (2001,)
    assert views.local_view.shape == (201,)
    assert views.odd_view.shape == (201,)
    assert views.even_view.shape == (201,)
    assert views.secondary_view.shape == (201,)

    for arr in [views.global_view, views.local_view, views.odd_view, views.even_view, views.secondary_view]:
        assert np.all(np.isfinite(arr))

    # AstroNet normalization contract: median ~ 0, min ~ -1
    assert abs(float(np.median(views.global_view))) < 1e-3
    assert abs(float(np.min(views.global_view)) + 1.0) < 1e-3
    assert abs(float(np.median(views.local_view))) < 1e-3
    assert abs(float(np.min(views.local_view)) + 1.0) < 1e-3

    # Primary transit dip must be centered near bin 100 of local_view
    min_idx = int(np.argmin(views.local_view))
    assert 85 <= min_idx <= 115

    # Odd and even depths should be nearly identical for a true planet
    odd_min = float(np.min(views.odd_view[85:116]))
    even_min = float(np.min(views.even_view[85:116]))
    assert abs(odd_min - even_min) < 0.15


def test_eclipsing_binary_preserves_odd_even_and_secondary_signatures() -> None:
    # Odd transits 2x deeper than even + clear 40% secondary eclipse at phase 0.5
    t, f = _simulate_light_curve(
        depth_odd=0.008, depth_even=0.004, secondary_depth=0.0032, noise_ppm=50.0
    )
    views = generate_views(t, f, period=5.0, t0=2.0, duration_hours=3.0, detrend=True)

    odd_depth = float(-np.min(views.odd_view[85:116]))
    even_depth = float(-np.min(views.even_view[85:116]))
    assert odd_depth > 1.5 * even_depth, f"Expected odd > 1.5x even, got odd={odd_depth}, even={even_depth}"

    sec_depth = float(-np.min(views.secondary_view[85:116]))
    assert sec_depth > 0.35, f"Expected clear secondary eclipse dip, got {sec_depth}"

    feats = extract_single_view_features(
        views.global_view, views.local_view, views.odd_view, views.even_view, views.secondary_view
    )
    assert feats["odd_even_depth_diff"] > 0.3
    assert feats["secondary_view_depth"] > 0.35


def test_pure_python_tfrecord_roundtrip(tmp_path: Path) -> None:
    gv = np.linspace(-1.0, 0.0, 2001, dtype=np.float32)
    lv = np.linspace(-1.0, 0.0, 201, dtype=np.float32)
    payload = encode_simple_tf_example(gv, lv, kepid=11442793, tce_plnt_num=8, av_training_set="PC")
    tfrec = tmp_path / "sample.tfrecord"
    write_tfrecord(tfrec, [payload])

    parsed = list(iter_tfrecord(tfrec))
    assert len(parsed) == 1
    ex = parsed[0]
    assert int(ex["kepid"][0]) == 11442793
    assert int(ex["tce_plnt_num"][0]) == 8
    assert ex["av_training_set"][0] == b"PC"
    assert np.allclose(ex["global_view"], gv, atol=1e-6)
    assert np.allclose(ex["local_view"], lv, atol=1e-6)
