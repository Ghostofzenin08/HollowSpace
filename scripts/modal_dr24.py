"""Modal cloud pipeline for full-scale Kepler DR24 streaming & 6-model Option B ablation.

Usage:
  0. Run a 200-star pre-flight dry run (throughput, retry logging, zero NaNs, holdout isolation):
     HOLLOWSPACE_MODAL_CPU_ONLY=1 modal run scripts/modal_dr24.py --stage dry-run
  1. Stream all 15,737 DR24 TCEs (9,865 unique stars) into Modal Volume:
     modal run scripts/modal_dr24.py --stage stream
  2. Run full 6-model ablation on GPU using persisted Volume arrays (no re-download):
     modal run scripts/modal_dr24.py --stage ablation
  3. Or run both end-to-end (requires Modal payment method for GPU):
     modal run scripts/modal_dr24.py --stage all
  4. Or run full 6-model ablation on parallel Modal CPU containers (zero GPU required):
     HOLLOWSPACE_MODAL_CPU_ONLY=1 modal run scripts/modal_dr24.py --stage ablation-cpu

After completion, sync artifacts and the compact test-only HDF5 slice locally:
  modal volume get hollowspace-dr24 artifacts ./artifacts
  modal volume get hollowspace-dr24 dr24/multiview_dr24_test.h5 ./data/processed/multiview_dr24.h5
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

APP_NAME = "hollowspace-dr24"
VOLUME_NAME = "hollowspace-dr24"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "astropy>=6.0,<8.0",
        "h5py>=3.11",
        "lightgbm>=4.5",
        "matplotlib>=3.9",
        "numpy>=1.26,<2.3",
        "onnx>=1.16",
        "onnxruntime>=1.19",
        "onnxscript>=0.1",
        "pandas>=2.2,<3.0.0",
        "pyarrow>=17.0",
        "pyyaml>=6.0",
        "requests>=2.32",
        "scikit-learn>=1.5",
        "scipy>=1.13",
        "seaborn>=0.13",
        "torch>=2.4",
        "tqdm>=4.66",
        "wotan>=1.10",
    )
    .env({"PYTHONPATH": "/root/repo/src", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(REPO_ROOT / "src"), remote_path="/root/repo/src")
    .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/root/repo/configs")
    .add_local_file(str(REPO_ROOT / "pyproject.toml"), remote_path="/root/repo/pyproject.toml")
    .add_local_file(
        str(REPO_ROOT / "data/processed/dr24_catalog_splits.parquet"),
        remote_path="/root/repo/data/processed/dr24_catalog_splits.parquet",
    )
)


@app.function(
    image=image,
    volumes={"/vol": volume},
    cpu=2,
    memory=4096,
    timeout=1800,
    max_containers=25,
)
def stream_star_batch(
    batch_id: int,
    kepids: list[int],
    max_quarters: int = 0,
    shard_subdir: str = "shards",
) -> dict[str, Any]:
    """Fetch one batch of deduplicated Kepler stars from AWS S3/STScI and save compact float32 shard."""
    import time

    import numpy as np
    import pandas as pd

    from exoplanet_finder.data.mast_stream import (
        process_single_star_tces,
        record_from_views,
        write_multiview_h5,
    )
    from exoplanet_finder.utils import load_yaml, setup_logging

    setup_logging()
    volume.reload()
    shard_path = Path(f"/vol/dr24/{shard_subdir}/batch_{batch_id:04d}.h5")
    stat_path = Path(f"/vol/dr24/{shard_subdir}/batch_{batch_id:04d}.json")
    if shard_path.exists() and stat_path.exists():
        return json.loads(stat_path.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    cfg = load_yaml("/root/repo/configs/data.yaml")
    splits_df = pd.read_parquet("/root/repo/data/processed/dr24_catalog_splits.parquet")
    kepid_set = {int(k) for k in kepids}
    sub_df = splits_df.loc[splits_df["kepid"].isin(kepid_set)].copy()

    q_cap = max_quarters if max_quarters > 0 else None
    records: list[dict[str, Any]] = []
    downloaded_stars = 0
    failed_stars: list[dict[str, Any]] = []
    skipped_tces = 0
    non_finite_views = 0

    for kepid, group in sub_df.groupby("kepid", sort=True):
        try:
            processed = process_single_star_tces(
                kepid=int(kepid),
                tce_rows=group,
                preproc_cfg=cfg["preprocessing"],
                cache_dir=None,
                cleanup_fits=True,
                max_quarters=q_cap,
                source="auto",
                allow_mast_fallback=False,
            )
            downloaded_stars += 1
            for row_dict, views in processed:
                rec = record_from_views(row_dict, views)
                for vk in ["global_view", "local_view", "odd_view", "even_view", "secondary_view"]:
                    if not bool(np.all(np.isfinite(rec[vk]))):
                        non_finite_views += 1
                records.append(rec)
        except Exception as exc:
            n_t = int(len(group))
            skipped_tces += n_t
            failed_stars.append({"kepid": int(kepid), "n_tces": n_t, "error": str(exc)})

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    if records:
        if non_finite_views > 0:
            raise ValueError(f"Batch {batch_id} produced {non_finite_views} non-finite views.")
        write_multiview_h5(shard_path, records, compression_opts=1)

    elapsed_s = max(time.perf_counter() - t_start, 1e-3)
    stats = {
        "batch_id": batch_id,
        "attempted_stars": int(sub_df["kepid"].nunique()),
        "downloaded_stars": downloaded_stars,
        "failed_stars": len(failed_stars),
        "target_tces": int(len(sub_df)),
        "processed_tces": len(records),
        "skipped_tces": skipped_tces,
        "non_finite_views": non_finite_views,
        "elapsed_s": round(elapsed_s, 2),
        "stars_per_sec": round(downloaded_stars / elapsed_s, 3),
        "tces_per_sec": round(len(records) / elapsed_s, 3),
        "failures": failed_stars,
    }
    stat_path.write_text(json.dumps(stats), encoding="utf-8")
    volume.commit()
    return stats


@app.function(
    image=image,
    volumes={"/vol": volume},
    cpu=4,
    memory=16384,
    timeout=3600,
)
def merge_and_persist_dataset(
    batch_stats: list[dict[str, Any]],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Merge shards into HDF5, audit zero NaNs/leakage, extract physics table & test slice."""
    import shutil

    import h5py
    import numpy as np
    import pandas as pd

    from exoplanet_finder.data.mast_stream import (
        build_physics_table_from_h5,
        extract_split_h5,
        merge_multiview_shards,
    )
    from exoplanet_finder.data.splits import assert_no_kepid_leakage
    from exoplanet_finder.utils import load_yaml

    volume.reload()
    cfg = load_yaml("/root/repo/configs/data.yaml")
    splits_df = pd.read_parquet("/root/repo/data/processed/dr24_catalog_splits.parquet")

    shard_subdir = "dry_run_shards" if dry_run else "shards"
    shard_dir = Path(f"/vol/dr24/{shard_subdir}")
    shard_paths = sorted(shard_dir.glob("batch_*.h5"))
    full_h5 = Path("/vol/dr24/dry_run_200.h5" if dry_run else "/vol/dr24/multiview_dr24_full.h5")
    test_h5 = Path("/vol/dr24/dry_run_200_test.h5" if dry_run else "/vol/dr24/multiview_dr24_test.h5")
    phys_parquet = Path(
        "/vol/dr24/dry_run_200_physics.parquet" if dry_run else "/vol/dr24/physics_features_dr24.parquet"
    )

    total_tces = merge_multiview_shards(shard_paths, full_h5)

    # Verify zero NaN/Inf views and zero kepid leakage (Kepler-90/80/10 isolated)
    with h5py.File(full_h5, "r") as hf:
        h5_meta = pd.DataFrame(
            {
                "kepid": hf["kepid"][:].astype(np.int64),
                "split": [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["split"][:]],
                "av_training_set": [
                    x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["av_training_set"][:]
                ],
            }
        )
        non_finite = {
            k: int((~np.isfinite(hf[k][:])).sum())
            for k in ["global_view", "local_view", "odd_view", "even_view", "secondary_view"]
        }
    if any(v > 0 for v in non_finite.values()):
        raise AssertionError(f"Non-finite values detected in {full_h5}: {non_finite}")

    holdout_kepids = [int(k) for k in cfg["splits"]["mandatory_holdout_kepids"]]
    assert_no_kepid_leakage(h5_meta, holdout_kepids, split_col="split")
    holdout_splits = (
        h5_meta.loc[h5_meta["kepid"].isin(holdout_kepids), ["kepid", "split"]]
        .drop_duplicates()
        .to_dict("records")
    )

    build_physics_table_from_h5(full_h5, phys_parquet)
    test_rows = extract_split_h5(full_h5, test_h5, splits=("test",))

    if not dry_run:
        shutil.copy2(
            "/root/repo/data/processed/dr24_catalog_splits.parquet",
            "/vol/dr24/dr24_catalog_splits.parquet",
        )

    all_failures = [f for b in batch_stats for f in b.get("failures", [])]
    total_elapsed = sum(float(b.get("elapsed_s", 0.0)) for b in batch_stats)
    split_counts = {str(k): int(v) for k, v in h5_meta["split"].value_counts().items()}
    class_counts = {str(k): int(v) for k, v in h5_meta["av_training_set"].value_counts().items()}
    test_sub = h5_meta.loc[h5_meta["split"] == "test"]
    test_class_counts = {str(k): int(v) for k, v in test_sub["av_training_set"].value_counts().items()}

    manifest = {
        "dry_run": dry_run,
        "catalog_total_tces": int(len(splits_df)),
        "catalog_unique_kepids": int(splits_df["kepid"].nunique()),
        "downloaded_stars": sum(int(b["downloaded_stars"]) for b in batch_stats),
        "failed_stars": sum(int(b["failed_stars"]) for b in batch_stats),
        "processed_tces": int(total_tces),
        "skipped_tces": sum(int(b["skipped_tces"]) for b in batch_stats),
        "non_finite_counts": non_finite,
        "holdout_isolation_verified": holdout_splits,
        "worker_cpu_seconds": round(total_elapsed, 2),
        "avg_stars_per_worker_sec": round(
            sum(int(b["downloaded_stars"]) for b in batch_stats) / max(total_elapsed, 1e-3), 3
        ),
        "unique_stars_in_h5": int(h5_meta["kepid"].nunique()),
        "test_slice_tces": int(test_rows),
        "split_counts": split_counts,
        "class_counts": class_counts,
        "test_class_counts": test_class_counts,
        "full_h5_mb": round(full_h5.stat().st_size / (1024 * 1024), 2),
        "test_h5_mb": round(test_h5.stat().st_size / (1024 * 1024), 2),
        "physics_parquet_mb": round(phys_parquet.stat().st_size / (1024 * 1024), 2),
        "failed_star_samples": all_failures[:100],
    }
    manifest_out = "/vol/dr24/dry_run_200.manifest.json" if dry_run else "/vol/dr24/stream_manifest.json"
    Path(manifest_out).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    shutil.rmtree(shard_dir, ignore_errors=True)
    volume.commit()
    return manifest


_GPU_TYPE = os.environ.get("HOLLOWSPACE_MODAL_GPU", "L4")
_CPU_ONLY = os.environ.get("HOLLOWSPACE_MODAL_CPU_ONLY", "0") == "1"


def _run_full_ablation_impl() -> dict[str, Any]:
    """Train & benchmark the 6-model Option B ablation on persisted DR24 Volume arrays."""
    import numpy as np

    from exoplanet_finder.evaluation.error_analysis import generate_comparison_report
    from exoplanet_finder.inference.onnx_export import export_ensemble_to_onnx
    from exoplanet_finder.models.baselines import train_and_evaluate_baselines
    from exoplanet_finder.training.train import train_ensemble
    from exoplanet_finder.utils import setup_logging
    from exoplanet_finder.visualization.plots import plot_pr_roc_calibration

    setup_logging()
    volume.reload()

    full_h5 = Path("/vol/dr24/multiview_dr24_full.h5")
    phys_parquet = Path("/vol/dr24/physics_features_dr24.parquet")
    if not full_h5.exists():
        raise FileNotFoundError(f"Missing {full_h5}. Run `--stage stream` first.")

    art_dir = Path("/vol/artifacts")
    base_dir = art_dir / "baselines"
    astronet_dir = art_dir / "checkpoints/astronet"
    res2_dir = art_dir / "checkpoints/astroresnet_2view"
    res5_dir = art_dir / "checkpoints/astroresnet"
    eval_dir = art_dir / "evaluation"
    onnx_dir = art_dir / "onnx/astroresnet"

    # 1. Baselines: Dummy, LogisticRegression, LightGBM
    train_and_evaluate_baselines(
        h5_path=full_h5,
        output_dir=base_dir,
        split_col="split",
        seed=42,
        physics_parquet=phys_parquet if phys_parquet.exists() else None,
    )

    # 2. Tune AstroNet-1D on Validation (BatchNorm + weight decay + class weighting & LR)
    astronet_cfg = "/root/repo/configs/astronet_baseline.yaml"
    sweep_candidates = [
        {"lr": 1.0e-4, "use_pos_weight": False, "tag": "bn_unweighted_lr1e-4"},
        {"lr": 1.0e-4, "use_pos_weight": True, "tag": "bn_posweight_lr1e-4"},
        {"lr": 5.0e-5, "use_pos_weight": False, "tag": "bn_unweighted_lr5e-5"},
    ]
    best_cand = sweep_candidates[0]
    best_score = -1.0
    sweep_log: list[dict[str, Any]] = []
    for cand in sweep_candidates:
        probe_dir = art_dir / f"checkpoints/_astronet_probe_{cand['tag']}"
        probe_meta = train_ensemble(
            config_path=astronet_cfg,
            h5_path=full_h5,
            epochs_override=25,
            ensemble_size_override=1,
            checkpoint_dir_override=probe_dir,
            lr_override=cand["lr"],
            use_pos_weight_override=cand["use_pos_weight"],
            min_epochs_override=8,
            warmup_epochs_override=2,
        )
        score = float(probe_meta["val_pr_auc"])
        sweep_log.append(
            {
                **cand,
                "val_pr_auc": score,
                "val_roc_auc": probe_meta["val_roc_auc"],
                "val_optimal_threshold": probe_meta["val_optimal_threshold"],
                "test_f1_val_tuned": probe_meta["test_f1_val_tuned"],
            }
        )
        if score > best_score:
            best_score = score
            best_cand = cand
        import shutil

        shutil.rmtree(probe_dir, ignore_errors=True)

    train_ensemble(
        config_path=astronet_cfg,
        h5_path=full_h5,
        epochs_override=45,
        ensemble_size_override=5,
        checkpoint_dir_override=astronet_dir,
        lr_override=best_cand["lr"],
        use_pos_weight_override=best_cand["use_pos_weight"],
        min_epochs_override=10,
        warmup_epochs_override=2,
    )

    # 3. AstroResNet-1D (2-view: Global + Local)
    res2_meta = train_ensemble(
        config_path="/root/repo/configs/astroresnet_2view.yaml",
        h5_path=full_h5,
        epochs_override=40,
        ensemble_size_override=5,
        checkpoint_dir_override=res2_dir,
    )

    # 4. AstroResNet-1D (5-view: Global + Local + Odd + Even + Secondary)
    res5_meta = train_ensemble(
        config_path="/root/repo/configs/astroresnet_multiview.yaml",
        h5_path=full_h5,
        epochs_override=40,
        ensemble_size_override=5,
        checkpoint_dir_override=res5_dir,
    )

    # 5. Unified 6-model evaluation & star-cluster bootstrap report
    pred_files = {
        "dummy_stratified": base_dir / "dummy_stratified_preds.npz",
        "logistic_regression_views": base_dir / "logistic_regression_views_preds.npz",
        "lightgbm_physics": base_dir / "lightgbm_physics_preds.npz",
        "astronet_1d": astronet_dir / "predictions.npz",
        "astroresnet_1d_2view": res2_dir / "predictions.npz",
        "astroresnet_1d": res5_dir / "predictions.npz",
    }
    report = generate_comparison_report(pred_files, eval_dir / "model_comparison.json", n_boot=1000)

    curve_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, npz_path in pred_files.items():
        if npz_path.exists():
            arr = np.load(npz_path)
            curve_inputs[name] = (arr["test_labels"], arr["test_probs"])
    plot_pr_roc_calibration(curve_inputs, eval_dir / "model_comparison_curves.png")

    # 6. Export winning AstroResNet ensemble (with validation-fold temperature scaling) to ONNX
    winner_dir = res5_dir if res5_meta["val_pr_auc"] >= res2_meta["val_pr_auc"] else res2_dir
    winner_name = "astroresnet_1d" if winner_dir == res5_dir else "astroresnet_1d_2view"
    onnx_meta = export_ensemble_to_onnx(
        checkpoint_dir=winner_dir,
        output_dir=onnx_dir,
        opset=17,
        h5_path=full_h5,
        parity_samples=512,
    )

    summary = {
        "winning_model": winner_name,
        "astronet_sweep": sweep_log,
        "astronet_selected": best_cand,
        "dataset_summary": report["dataset_summary"],
        "models": {
            k: {
                "pr_auc": v["test_metrics"]["pr_auc"],
                "roc_auc": v["test_metrics"]["roc_auc"],
                "f1_at_05": v["test_metrics"]["f1"],
                "f1_val_tuned": v["test_metrics"].get("f1_val_tuned"),
                "ece": v["test_metrics"]["ece"],
                "brier_score": v["test_metrics"]["brier_score"],
                "recall_at_90_prec": v["test_metrics"]["recall_at_90_prec"],
                "precision_at_100": v["test_metrics"]["precision_at_100"],
                "calibration_summary": v.get("calibration_summary"),
            }
            for k, v in report["models"].items()
        },
        "pairwise_tests": report["pairwise_tests"],
        "multiview_ablation_delta": report.get("multiview_ablation_delta"),
        "onnx_export": onnx_meta,
    }
    (art_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    return summary


if not _CPU_ONLY:
    run_full_ablation = app.function(
        image=image,
        volumes={"/vol": volume},
        gpu=_GPU_TYPE,
        cpu=4,
        memory=16384,
        timeout=7200,
    )(_run_full_ablation_impl)
else:
    run_full_ablation = None


@app.function(
    image=image,
    volumes={"/vol": volume},
    cpu=4,
    memory=16384,
    timeout=3600,
)
def run_baselines_cpu() -> dict[str, str]:
    """Run Dummy, LogisticRegression, and LightGBM baselines using persisted Volume arrays."""
    from exoplanet_finder.models.baselines import train_and_evaluate_baselines
    from exoplanet_finder.utils import setup_logging

    setup_logging()
    volume.reload()
    full_h5 = Path("/vol/dr24/multiview_dr24_full.h5")
    phys_parquet = Path("/vol/dr24/physics_features_dr24.parquet")
    base_dir = Path("/vol/artifacts/baselines")
    if (base_dir / "lightgbm_physics_preds.npz").exists() and (base_dir / "logistic_regression_views_preds.npz").exists():
        return {"status": "cached", "output_dir": str(base_dir)}
    train_and_evaluate_baselines(
        h5_path=full_h5,
        output_dir=base_dir,
        split_col="split",
        seed=42,
        physics_parquet=phys_parquet if phys_parquet.exists() else None,
    )
    volume.commit()
    return {"status": "ok", "output_dir": str(base_dir)}


@app.function(
    image=image,
    volumes={"/vol": volume},
    cpu=8,
    memory=8192,
    timeout=7200,
    max_containers=10,
)
def train_member_cpu(
    config_path: str,
    checkpoint_dir: str,
    member_idx: int,
    epochs: int,
    batch_size: int | None = 128,
    patience: int | None = 7,
    lr: float | None = None,
    use_pos_weight: bool | None = None,
    min_epochs: int | None = None,
    warmup_epochs: int | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Train & evaluate a single ensemble member on an 8-vCPU Modal container."""
    import time

    import torch

    from exoplanet_finder.training.train import train_and_eval_member
    from exoplanet_finder.utils import setup_logging

    os.environ["OMP_NUM_THREADS"] = "8"
    os.environ["MKL_NUM_THREADS"] = "8"
    torch.set_num_threads(8)
    setup_logging()
    volume.reload()

    res = train_and_eval_member(
        config_path=config_path,
        h5_path=Path("/vol/dr24/multiview_dr24_full.h5"),
        member_idx=member_idx,
        split_col="split",
        prefer_gpu=False,
        resume=resume,
        epochs_override=epochs,
        batch_size_override=batch_size,
        patience_override=patience,
        checkpoint_dir_override=checkpoint_dir,
        lr_override=lr,
        use_pos_weight_override=use_pos_weight,
        min_epochs_override=min_epochs,
        warmup_epochs_override=warmup_epochs,
    )
    for attempt in range(4):
        try:
            volume.commit()
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    return res


@app.function(
    image=image,
    volumes={"/vol": volume},
    cpu=4,
    memory=16384,
    timeout=3600,
)
def finalize_ablation_cpu(
    best_astronet: dict[str, Any],
    sweep_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate parallel CPU members, fit validation temperature scaling, verify ONNX parity."""
    import shutil

    import numpy as np

    from exoplanet_finder.evaluation.error_analysis import generate_comparison_report
    from exoplanet_finder.inference.onnx_export import export_ensemble_to_onnx
    from exoplanet_finder.training.train import finalize_ensemble_from_members
    from exoplanet_finder.utils import setup_logging
    from exoplanet_finder.visualization.plots import plot_pr_roc_calibration

    setup_logging()
    volume.reload()

    full_h5 = Path("/vol/dr24/multiview_dr24_full.h5")
    art_dir = Path("/vol/artifacts")
    base_dir = art_dir / "baselines"
    astronet_dir = art_dir / "checkpoints/astronet"
    res2_dir = art_dir / "checkpoints/astroresnet_2view"
    res5_dir = art_dir / "checkpoints/astroresnet"
    eval_dir = art_dir / "evaluation"
    onnx_dir = art_dir / "onnx/astroresnet"

    # Clean temporary AstroNet probe checkpoints from Volume
    for p in (art_dir / "checkpoints").glob("_astronet_probe_*"):
        shutil.rmtree(p, ignore_errors=True)

    finalize_ensemble_from_members(
        config_path="/root/repo/configs/astronet_baseline.yaml",
        h5_path=full_h5,
        epochs_override=30,
        ensemble_size_override=5,
        batch_size_override=128,
        patience_override=7,
        checkpoint_dir_override=astronet_dir,
        lr_override=best_astronet["lr"],
        use_pos_weight_override=best_astronet["use_pos_weight"],
        min_epochs_override=6,
        warmup_epochs_override=2,
    )
    res2_meta = finalize_ensemble_from_members(
        config_path="/root/repo/configs/astroresnet_2view.yaml",
        h5_path=full_h5,
        epochs_override=30,
        ensemble_size_override=5,
        batch_size_override=128,
        patience_override=7,
        checkpoint_dir_override=res2_dir,
        min_epochs_override=6,
    )
    res5_meta = finalize_ensemble_from_members(
        config_path="/root/repo/configs/astroresnet_multiview.yaml",
        h5_path=full_h5,
        epochs_override=30,
        ensemble_size_override=5,
        batch_size_override=128,
        patience_override=7,
        checkpoint_dir_override=res5_dir,
        min_epochs_override=6,
    )

    pred_files = {
        "dummy_stratified": base_dir / "dummy_stratified_preds.npz",
        "logistic_regression_views": base_dir / "logistic_regression_views_preds.npz",
        "lightgbm_physics": base_dir / "lightgbm_physics_preds.npz",
        "astronet_1d": astronet_dir / "predictions.npz",
        "astroresnet_1d_2view": res2_dir / "predictions.npz",
        "astroresnet_1d": res5_dir / "predictions.npz",
    }
    report = generate_comparison_report(pred_files, eval_dir / "model_comparison.json", n_boot=1000)

    curve_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, npz_path in pred_files.items():
        if npz_path.exists():
            arr = np.load(npz_path)
            curve_inputs[name] = (arr["test_labels"], arr["test_probs"])
    plot_pr_roc_calibration(curve_inputs, eval_dir / "model_comparison_curves.png")

    winner_dir = res5_dir if res5_meta["val_pr_auc"] >= res2_meta["val_pr_auc"] else res2_dir
    winner_name = "astroresnet_1d" if winner_dir == res5_dir else "astroresnet_1d_2view"
    onnx_meta = export_ensemble_to_onnx(
        checkpoint_dir=winner_dir,
        output_dir=onnx_dir,
        opset=17,
        h5_path=full_h5,
        parity_samples=512,
    )

    summary = {
        "winning_model": winner_name,
        "compute_mode": "modal_parallel_cpu",
        "astronet_sweep": sweep_log,
        "astronet_selected": best_astronet,
        "dataset_summary": report["dataset_summary"],
        "models": {
            k: {
                "pr_auc": v["test_metrics"]["pr_auc"],
                "roc_auc": v["test_metrics"]["roc_auc"],
                "f1_at_05": v["test_metrics"]["f1"],
                "f1_val_tuned": v["test_metrics"].get("f1_val_tuned"),
                "ece": v["test_metrics"]["ece"],
                "brier_score": v["test_metrics"]["brier_score"],
                "recall_at_90_prec": v["test_metrics"]["recall_at_90_prec"],
                "precision_at_100": v["test_metrics"]["precision_at_100"],
                "calibration_summary": v.get("calibration_summary"),
            }
            for k, v in report["models"].items()
        },
        "pairwise_tests": report["pairwise_tests"],
        "multiview_ablation_delta": report.get("multiview_ablation_delta"),
        "onnx_export": onnx_meta,
    }
    (art_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    return summary


@app.function(
    image=image,
    volumes={"/vol": volume},
    cpu=2,
    memory=2048,
    timeout=7200,
)
def orchestrate_ablation_cpu() -> dict[str, Any]:
    """Remote coordinator running all baselines, probes, 15 members, and finalization inside Modal."""
    print("Launching parallel 8-vCPU 6-model Option B ablation on Modal (max_containers=10)...")
    baselines_call = run_baselines_cpu.spawn()

    sweep_candidates = [
        {"lr": 1.0e-4, "use_pos_weight": False, "tag": "bn_unweighted_lr1e-4"},
        {"lr": 1.0e-4, "use_pos_weight": True, "tag": "bn_posweight_lr1e-4"},
        {"lr": 5.0e-5, "use_pos_weight": False, "tag": "bn_unweighted_lr5e-5"},
    ]
    probe_calls = [
        (
            cand,
            train_member_cpu.spawn(
                config_path="/root/repo/configs/astronet_baseline.yaml",
                checkpoint_dir=f"/vol/artifacts/checkpoints/_astronet_probe_{cand['tag']}",
                member_idx=0,
                epochs=20,
                batch_size=128,
                patience=6,
                lr=cand["lr"],
                use_pos_weight=cand["use_pos_weight"],
                min_epochs=6,
                warmup_epochs=2,
                resume=False,
            ),
        )
        for cand in sweep_candidates
    ]
    resnet2_calls = [
        train_member_cpu.spawn(
            config_path="/root/repo/configs/astroresnet_2view.yaml",
            checkpoint_dir="/vol/artifacts/checkpoints/astroresnet_2view",
            member_idx=m_idx,
            epochs=30,
            batch_size=128,
            patience=7,
            min_epochs=6,
        )
        for m_idx in range(5)
    ]
    resnet5_calls = [
        train_member_cpu.spawn(
            config_path="/root/repo/configs/astroresnet_multiview.yaml",
            checkpoint_dir="/vol/artifacts/checkpoints/astroresnet",
            member_idx=m_idx,
            epochs=30,
            batch_size=128,
            patience=7,
            min_epochs=6,
        )
        for m_idx in range(5)
    ]

    sweep_log: list[dict[str, Any]] = []
    best_cand = sweep_candidates[0]
    best_score = -1.0
    for cand, call in probe_calls:
        res = call.get()
        score = float(res["val_pr_auc"])
        sweep_log.append({**cand, "val_pr_auc": score})
        print(f"  [AstroNet sweep] {cand['tag']} -> Val PR-AUC = {score:.4f}")
        if score > best_score:
            best_score = score
            best_cand = cand

    print(f"  -> Selected AstroNet-1D config: {best_cand['tag']} (Val PR-AUC={best_score:.4f})")
    astronet_calls = [
        train_member_cpu.spawn(
            config_path="/root/repo/configs/astronet_baseline.yaml",
            checkpoint_dir="/vol/artifacts/checkpoints/astronet",
            member_idx=m_idx,
            epochs=30,
            batch_size=128,
            patience=7,
            lr=best_cand["lr"],
            use_pos_weight=best_cand["use_pos_weight"],
            min_epochs=6,
            warmup_epochs=2,
        )
        for m_idx in range(5)
    ]

    base_res = baselines_call.get()
    print(f"  -> Baselines complete: {base_res}")
    for idx, c in enumerate(resnet2_calls):
        r = c.get()
        print(f"  -> AstroResNet-1D (2-view) member {idx + 1}/5 val_PR_AUC={r['val_pr_auc']:.4f}")
    for idx, c in enumerate(resnet5_calls):
        r = c.get()
        print(f"  -> AstroResNet-1D (5-view) member {idx + 1}/5 val_PR_AUC={r['val_pr_auc']:.4f}")
    for idx, c in enumerate(astronet_calls):
        r = c.get()
        print(f"  -> AstroNet-1D member {idx + 1}/5 val_PR_AUC={r['val_pr_auc']:.4f}")

    summary = finalize_ablation_cpu.remote(best_cand, sweep_log)
    print("\n=== FULL DR24 ABLATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


@app.function(image=image, volumes={"/vol": volume}, timeout=120)
def check_persisted_dataset() -> dict[str, Any]:
    """Check Modal Volume state and return sorted unique DR24 kepids (avoids local pandas dep)."""
    import pandas as pd

    volume.reload()
    full_h5 = Path("/vol/dr24/multiview_dr24_full.h5")
    phys_pq = Path("/vol/dr24/physics_features_dr24.parquet")
    manifest_p = Path("/vol/dr24/stream_manifest.json")
    splits_df = pd.read_parquet("/root/repo/data/processed/dr24_catalog_splits.parquet")
    kepids = sorted(int(k) for k in splits_df["kepid"].unique())
    return {
        "exists": full_h5.exists() and phys_pq.exists(),
        "manifest": json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else None,
        "kepids": kepids,
    }


@app.local_entrypoint()
def main(
    stage: str = "all",
    batch_size: int = 100,
    max_quarters: int = 0,
    limit_stars: int = 0,
    force_stream: bool = False,
) -> None:
    """Run DR24 Modal pre-flight dry-run, streaming, and/or GPU/CPU ablation."""
    if stage == "dry-run":
        existing = check_persisted_dataset.remote()
        kepids = existing["kepids"]
        holdouts = [11442793, 4852528, 11904151]
        n_target = limit_stars if limit_stars > 0 else 200
        dry_kepids = sorted(set(holdouts) | set(kepids[: max(1, n_target - len(holdouts))]))
        bs = min(batch_size, 50)
        batches = [
            (idx, dry_kepids[i : i + bs], max_quarters, "dry_run_shards")
            for idx, i in enumerate(range(0, len(dry_kepids), bs))
        ]
        print(f"Pre-flight 200-star dry run: {len(dry_kepids)} stars across {len(batches)} batches...")
        batch_stats = list(stream_star_batch.starmap(batches))
        manifest = merge_and_persist_dataset.remote(batch_stats, dry_run=True)
        print("\n=== PRE-FLIGHT DRY RUN MANIFEST ===")
        print(json.dumps(manifest, indent=2))
        return

    if stage in {"all", "stream"}:
        existing = check_persisted_dataset.remote()
        if existing["exists"] and not force_stream:
            print("Persisted DR24 float32 HDF5 + physics table already exist on Modal Volume; skipping download.")
            if existing["manifest"]:
                print(json.dumps(existing["manifest"], indent=2))
        else:
            kepids = existing["kepids"]
            if limit_stars > 0:
                kepids = kepids[:limit_stars]
            batches = [
                (idx, kepids[i : i + batch_size], max_quarters)
                for idx, i in enumerate(range(0, len(kepids), batch_size))
            ]
            print(
                f"Dispatching {len(batches)} batches covering {len(kepids)} unique stars "
                f"(capped at max_containers=25, source=s3://stpubdata -> STScI fallback)..."
            )
            batch_stats = list(stream_star_batch.starmap(batches))
            manifest = merge_and_persist_dataset.remote(batch_stats)
            print("\n=== DR24 STREAM MANIFEST ===")
            print(json.dumps(manifest, indent=2))

    if stage in {"all", "ablation"}:
        if os.environ.get("HOLLOWSPACE_DRY_RUN") == "1":
            return
        print("\nLaunching GPU 6-model Option B ablation on Modal...")
        summary = run_full_ablation.remote()
        print("\n=== FULL DR24 ABLATION SUMMARY ===")
        print(json.dumps(summary, indent=2))
        print(
            "\nNext: pull artifacts locally with:\n"
            f"  modal volume get {VOLUME_NAME} artifacts ./artifacts\n"
            f"  modal volume get {VOLUME_NAME} dr24/multiview_dr24_test.h5 ./data/processed/multiview_dr24.h5"
        )

    if stage == "ablation-cpu":
        if os.environ.get("HOLLOWSPACE_DRY_RUN") == "1":
            return
        print("\nSpawning remote Modal CPU ablation orchestrator (detached-safe)...")
        call = orchestrate_ablation_cpu.spawn()
        print(f"Spawned orchestrate_ablation_cpu call_id={call.object_id}")
        if os.environ.get("HOLLOWSPACE_WAIT_DETACHED", "1") == "1":
            summary = call.get()
            print(json.dumps(summary, indent=2))
            print(
                "\nNext: pull artifacts locally with:\n"
                f"  modal volume get {VOLUME_NAME} artifacts ./artifacts\n"
                f"  modal volume get {VOLUME_NAME} dr24/multiview_dr24_test.h5 ./data/processed/multiview_dr24.h5"
            )
