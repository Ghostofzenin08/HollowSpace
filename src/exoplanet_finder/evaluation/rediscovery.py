"""Phase 6: Strictly out-of-sample live rediscovery of Kepler-90i, Kepler-10b, and Eclipsing Binaries."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from exoplanet_finder.data.mast_stream import _cleanup_star_fits, fetch_kepler_light_curve
from exoplanet_finder.data.preprocessing import generate_views
from exoplanet_finder.evaluation.gradcam import compute_ensemble_gradcam
from exoplanet_finder.models.ensemble import ExoplanetEnsemble
from exoplanet_finder.utils import get_project_root, load_yaml, setup_logging
from exoplanet_finder.visualization.plots import (
    plot_gradcam_inspection,
    plot_kepler90i_vs_eclipsing_binary,
)

logger = logging.getLogger(__name__)


def verify_holdout_purity(splits_parquet: Path, kepids: list[int]) -> None:
    """Confirm showcase stars never appeared in training or validation splits."""
    if not splits_parquet.exists():
        logger.warning("Splits parquet not found at %s; skipping holdout audit.", splits_parquet)
        return
    df = pd.read_parquet(splits_parquet)
    contaminated = df.loc[df["kepid"].isin(kepids) & df["split"].isin(["train", "val"])]
    if len(contaminated) > 0:
        raise AssertionError(f"Showcase stars leaked into train/val: {contaminated['kepid'].unique().tolist()}")


def run_rediscovery_benchmark(
    checkpoint_dir: str | Path,
    config_path: str | Path = "configs/data.yaml",
    output_dir: str | Path = "artifacts/rediscovery",
    cleanup_fits: bool = True,
) -> dict[str, Any]:
    """Fetch live Kepler telemetry for held-out planets & eclipsing binaries and score them."""
    cfg = load_yaml(config_path)
    root = get_project_root()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = root / cfg["paths"]["fits_cache"]

    ensemble = ExoplanetEnsemble.from_checkpoint_dir(checkpoint_dir, device="cpu")
    splits_path = root / cfg["paths"]["catalog_splits"]

    targets: list[dict[str, Any]] = [
        dict(cfg["showcase_targets"]["kepler_90i"]),
        dict(cfg["showcase_targets"]["kepler_10b"]),
    ]

    # Pick 2 clear held-out AFP (Eclipsing Binary) targets from the Test split
    if splits_path.exists():
        splits_df = pd.read_parquet(splits_path)
        verify_holdout_purity(splits_path, [int(t["kepid"]) for t in targets])
        eb_pool = splits_df.loc[
            (splits_df["split"] == "test")
            & (splits_df["av_training_set"] == "AFP")
            & (splits_df["tce_model_snr"] >= 20.0)
            & (splits_df["tce_period"].between(1.0, 20.0))
        ].sort_values("tce_model_snr", ascending=False)
        for _idx, row in eb_pool.head(2).iterrows():
            targets.append(
                {
                    "name": f"Held-Out Eclipsing Binary (TCE {row['tce_id']})",
                    "kepid": int(row["kepid"]),
                    "period": float(row["tce_period"]),
                    "t0": float(row["tce_time0bk"]),
                    "duration_hours": float(row["tce_duration"]),
                    "expected_label": 0,
                }
            )

    preproc = cfg["preprocessing"]
    results: list[dict[str, Any]] = []
    bundles: dict[str, dict[str, Any]] = {}

    for tgt in targets:
        kepid = int(tgt["kepid"])
        logger.info("Live MAST fetch & inference for %s (KIC %d)...", tgt["name"], kepid)
        try:
            time_vals, flux_vals = fetch_kepler_light_curve(
                kepid=kepid,
                download_dir=cache_dir,
                flux_column=preproc["flux_column"],
                quality_bitmask=preproc["quality_bitmask"],
            )
            views = generate_views(
                time=time_vals,
                flux=flux_vals,
                period=float(tgt["period"]),
                t0=float(tgt["t0"]),
                duration_hours=float(tgt["duration_hours"]),
                detrend=True,
                detrend_method=preproc["detrend_method"],
            )
            pred = ensemble.predict_views(
                views.global_view,
                views.local_view,
                views.odd_view,
                views.even_view,
                views.secondary_view,
            )
            cams = compute_ensemble_gradcam(
                ensemble,
                views.global_view,
                views.local_view,
                views.odd_view,
                views.even_view,
                views.secondary_view,
            )

            safe_slug = tgt["name"].lower().replace(" ", "_").replace("(", "").replace(")", "")
            fig_path = plot_gradcam_inspection(
                views=views,
                probability=pred["probability"],
                std_prob=pred["std_member_prob"],
                global_cam=cams["global_cam"],
                local_cam=cams["local_cam"],
                title=f"{tgt['name']} (KIC {kepid})",
                subtitle=f"P={tgt['period']:.5f} d | t0={tgt['t0']:.3f} BKJD | dur={tgt['duration_hours']:.2f} h",
                out_path=out_dir / f"{safe_slug}_gradcam.png",
            )
            rec = {
                "name": tgt["name"],
                "kepid": kepid,
                "expected_label": int(tgt["expected_label"]),
                "prediction": pred,
                "figure": str(fig_path),
            }
            results.append(rec)
            bundles[tgt["name"]] = {**rec, "views": views, "gradcam": cams}
            logger.info(
                "  -> %s | P(Planet)=%.4f ± %.4f (expected=%d)",
                tgt["name"],
                pred["probability"],
                pred["std_member_prob"],
                tgt["expected_label"],
            )
        finally:
            if cleanup_fits:
                _cleanup_star_fits(cache_dir, kepid)

    # Generate hero comparison plot contrasting Kepler-90i vs the cleanest rejected EB
    eb_keys = [k for k in bundles if "Eclipsing Binary" in k]
    hero_path = None
    if "Kepler-90i" in bundles and eb_keys:
        best_eb = min(eb_keys, key=lambda k: bundles[k]["prediction"]["probability"])
        hero_path = str(
            plot_kepler90i_vs_eclipsing_binary(
                bundles["Kepler-90i"],
                bundles[best_eb],
                out_path=out_dir / "kepler90i_vs_eclipsing_binary.png",
            )
        )

    summary = {"targets": results, "hero_figure": hero_path}
    (out_dir / "rediscovery_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run out-of-sample live Kepler-90i rediscovery benchmark.")
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints/astroresnet")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--output-dir", default="artifacts/rediscovery")
    args = parser.parse_args()
    summary = run_rediscovery_benchmark(args.checkpoint_dir, args.config, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
