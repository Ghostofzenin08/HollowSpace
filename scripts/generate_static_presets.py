"""Pre-compute static JSON analysis bundles for the 4 HollowSpace showcase targets.

Outputs compact JSON bundles (detrended light curve, BLS periodogram, 5 folded views,
auxiliary diagnostics, 1D Grad-CAM, ONNX ensemble prediction, and 6-check scorecard)
into ``frontend/public/presets/<preset_id>.json`` so the web UI renders Kepler-90i
instantly on load (<100ms) without waiting on Render cold starts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import (  # noqa: E402
    CACHE,
    DATA_CFG,
    _run_full_analysis_bundle,
    list_presets,
)
from exoplanet_finder.data.mission_loader import load_mission_light_curve  # noqa: E402
from exoplanet_finder.search.blind_search import (  # noqa: E402
    candidate_to_dict,
    run_blind_transit_search,
)

OUT_DIR = ROOT / "frontend" / "public" / "presets"


def build_all_presets() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    presets = list_presets()["presets"]

    for p in presets:
        pid = p["id"]
        target = p["target"]
        mission = p["mission"]
        mode = p["mode"]
        max_segments = 2 if mission == "tess" else (16 if mode == "manual" else 6)
        cache_key = f"{mission}:{target.strip().lower()}:{max_segments}"

        print(f"\n=== [{pid}] {p['name']} ({target}, mission={mission}, mode={mode}, segs={max_segments}) ===")
        payload = CACHE.get(cache_key)
        if payload is None:
            print("  Fetching light curve from NASA MAST...")
            payload = load_mission_light_curve(
                target=target,
                mission=mission,
                max_segments=max_segments,
                cache_dir=ROOT / DATA_CFG["paths"]["fits_cache"],
            )
            CACHE.put(cache_key, payload)
        else:
            print(f"  Loaded from local SQLite cache ({len(payload.time):,} cadences)")

        print("  Running BLS blind search for periodogram...")
        search_res = run_blind_transit_search(
            payload.time,
            payload.flux,
            method="bls",
            max_planets=3,
        )
        candidates_dicts = [candidate_to_dict(c) for c in search_res.candidates]

        if mode == "blind" and search_res.candidates:
            top = search_res.candidates[0]
            period = top.period
            t0 = top.t0
            duration_h = top.duration_hours
            used_method = search_res.method
        else:
            period = float(p["period"])
            t0 = float(p["t0"])
            duration_h = float(p["duration_hours"])
            used_method = "bls"

        bundle = _run_full_analysis_bundle(
            payload=payload,
            cache_key="",
            period=period,
            t0=t0,
            duration_hours=duration_h,
            detrended_time=search_res.detrended_time,
            detrended_flux=search_res.detrended_flux,
            trend_flux=search_res.trend_flux,
            candidates=candidates_dicts,
            period_grid=search_res.period_grid,
            power_grid=search_res.power_grid,
            search_method=used_method,
        )

        # Strip server-local cache_key and unused raw timeline arrays to keep static assets lean
        bundle.pop("cache_key", None)
        if "timeline" in bundle and isinstance(bundle["timeline"], dict):
            bundle["timeline"].pop("raw_time", None)
            bundle["timeline"].pop("raw_flux", None)

        out_path = OUT_DIR / f"{pid}.json"
        text = json.dumps(bundle, separators=(",", ":"), allow_nan=False)
        out_path.write_text(text, encoding="utf-8")

        pred = bundle["prediction"]
        eph = bundle["ephemeris"]
        print(
            f"  Saved {out_path.relative_to(ROOT)} ({len(text) / 1024:.1f} KB) | "
            f"P={eph['period']:.5f} d, depth={eph.get('depth_ppm')} ppm, snr={eph.get('snr')} | "
            f"P(Planet)={pred['probability']:.3f} ± {pred['std_member_prob']:.3f} | "
            f"periodogram={len(bundle['periodogram']['periods'])} pts, "
            f"timeline={len(bundle['timeline']['detrended_time'])} pts"
        )


if __name__ == "__main__":
    build_all_presets()
