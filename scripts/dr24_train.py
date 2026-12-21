"""Stage 2: Standalone platform-agnostic GPU/CPU 6-model DR24 trainer & ONNX packager (Kaggle T4 / Colab T4 / Local).

Loads precomputed `dr24_5view.npz` (or `.h5`) once directly into RAM (zero disk I/O bottleneck),
uses `torch.amp.autocast("cuda", dtype=torch.float16)` + `batch_size=256` on GPU, runs the 6-model
Option B ablation:
  1. dummy_stratified
  2. logistic_regression_views (2-view)
  3. lightgbm_physics
  4. astronet_1d (2-view with BatchNorm + validation sweep + threshold tuning)
  5. astroresnet_1d_2view (2-view)
  6. astroresnet_1d (5-view)
Computes validation-fold temperature scaling (reporting ECE & Brier before/after scaling), paired
star-cluster bootstrap tests, 2-view vs 5-view AFP rejection deltas, ONNX Runtime export + numerical
parity verification, holdout target scoring, and bundles outputs into a single `dr24_artifacts.zip`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

logger = logging.getLogger("dr24_train")


def discover_data_path(explicit_path: str | Path | None) -> Path:
    """Resolve `dr24_5view.npz` (or `.h5`) across Kaggle input/working, Colab, and local repo paths."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Dataset file not found: {p}")
        return p

    candidates: list[Path] = [
        Path("/kaggle/working/dr24_stage1/dr24_5view.npz"),
        REPO_ROOT / "data/processed/dr24_stage1/dr24_5view.npz",
        REPO_ROOT / "data/processed/multiview_dr24_full.h5",
    ]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        candidates.extend(sorted(kaggle_in.rglob("dr24_5view.npz")))

    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Could not locate `dr24_5view.npz`. Pass `--data-path` or attach Stage 1 dataset under `/kaggle/input`."
    )


def _audit_splits_cache(
    splits_cache: dict[str, dict[str, Any]],
    holdout_kepids: list[int],
) -> None:
    """Verify zero non-finite views and strict kepid split isolation across loaded RAM slices."""
    from exoplanet_finder.data.splits import assert_no_kepid_leakage

    rows: list[pd.DataFrame] = []
    for split_name, data in splits_cache.items():
        if len(data["label"]) == 0:
            continue
        for key in ("global_view", "local_view", "odd_view", "even_view", "secondary_view"):
            if key in data and not bool(np.all(np.isfinite(data[key]))):
                n_bad = int((~np.isfinite(data[key])).sum())
                raise AssertionError(f"Non-finite values in split={split_name} field={key}: {n_bad}")
        rows.append(
            pd.DataFrame(
                {
                    "kepid": np.asarray(data["kepid"], dtype=np.int64),
                    "split": [split_name] * len(data["kepid"]),
                }
            )
        )
    if rows:
        meta_df = pd.concat(rows, ignore_index=True)
        assert_no_kepid_leakage(meta_df, holdout_kepids, split_col="split")


def _score_showcase_holdout_onnx(
    onnx_dir: Path,
    holdout_data: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Score isolated Kepler-90 / Kepler-80 / Kepler-10 holdout TCEs with exported ONNX ensemble."""
    if holdout_data is None or len(holdout_data.get("label", [])) == 0:
        return []
    from exoplanet_finder.inference.onnx_ensemble import OnnxExoplanetEnsemble

    ens = OnnxExoplanetEnsemble(onnx_dir)
    results: list[dict[str, Any]] = []
    n = len(holdout_data["label"])
    for i in range(n):
        pred = ens.predict_views(
            holdout_data["global_view"][i],
            holdout_data["local_view"][i],
            odd_view=holdout_data["odd_view"][i] if "odd_view" in holdout_data else None,
            even_view=holdout_data["even_view"][i] if "even_view" in holdout_data else None,
            secondary_view=holdout_data["secondary_view"][i] if "secondary_view" in holdout_data else None,
        )
        results.append(
            {
                "tce_id": str(holdout_data["tce_id"][i]),
                "kepid": int(holdout_data["kepid"][i]),
                "av_training_set": str(holdout_data["av_training_set"][i]),
                "tce_period": float(holdout_data["tce_period"][i]) if "tce_period" in holdout_data else None,
                "probability": round(float(pred["probability"]), 4),
                "std_member_prob": round(float(pred["std_member_prob"]), 4),
            }
        )
    return results


def _package_artifacts_zip(
    art_dir: Path,
    zip_path: Path,
    include_astronet_weights: bool = False,
) -> Path:
    """Bundle baselines, checkpoints, evaluation reports, and ONNX weights into `dr24_artifacts.zip`."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    include_roots = ("ablation_summary.json", "baselines", "evaluation", "onnx", "checkpoints")
    excluded_dir_names = {"_astronet_probe_"}

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel_root in include_roots:
            target = art_dir / rel_root
            if not target.exists():
                continue
            if target.is_file():
                zf.write(target, arcname=rel_root)
                continue
            for file_path in sorted(target.rglob("*")):
                if not file_path.is_file():
                    continue
                rel_p = file_path.relative_to(art_dir)
                rel_posix = rel_p.as_posix()
                if any(part.startswith(ex) for part in rel_p.parts for ex in excluded_dir_names):
                    continue
                if (
                    not include_astronet_weights
                    and rel_posix.startswith("checkpoints/astronet/")
                    and file_path.suffix in {".pt", ".pth"}
                ):
                    continue
                zf.write(file_path, arcname=rel_posix)

    tmp_zip.replace(zip_path)
    return zip_path


def run_dr24_train(
    data_path: str | Path | None = None,
    physics_parquet: str | Path | None = None,
    output_dir: str | Path = "artifacts",
    zip_path: str | Path | None = None,
    config_dir: str | Path = "configs",
    batch_size: int = 256,
    epochs: int = 40,
    astronet_epochs: int = 0,
    ensemble_size: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
    skip_astronet_sweep: bool = False,
    zip_include_astronet_weights: bool = False,
) -> dict[str, Any]:
    """Run full in-RAM Stage 2 training, calibration, ONNX parity verification, and ZIP packaging."""
    import torch

    from exoplanet_finder.data.dataset import prepare_splits_cache
    from exoplanet_finder.evaluation.error_analysis import generate_comparison_report
    from exoplanet_finder.inference.onnx_export import export_ensemble_to_onnx
    from exoplanet_finder.models.baselines import train_and_evaluate_baselines
    from exoplanet_finder.training.train import train_ensemble
    from exoplanet_finder.utils import load_yaml, setup_logging
    from exoplanet_finder.visualization.plots import plot_pr_roc_calibration

    setup_logging()
    t_start = time.perf_counter()

    resolved_data = discover_data_path(data_path)
    cfg_dir = Path(config_dir)
    if not cfg_dir.is_absolute():
        cfg_dir = REPO_ROOT / cfg_dir
    data_cfg = load_yaml(cfg_dir / "data.yaml")
    holdout_kepids = [int(k) for k in data_cfg["splits"]["mandatory_holdout_kepids"]]

    phys_path: Path | None = None
    if physics_parquet is not None:
        cand = Path(physics_parquet)
        if not cand.is_absolute():
            cand = REPO_ROOT / cand
        if cand.exists():
            phys_path = cand
    else:
        sibling = resolved_data.parent / "dr24_physics.parquet"
        if sibling.exists():
            phys_path = sibling

    art_dir = Path(output_dir)
    if not art_dir.is_absolute():
        art_dir = REPO_ROOT / art_dir
    art_dir.mkdir(parents=True, exist_ok=True)
    out_zip = Path(zip_path) if zip_path is not None else (art_dir / "dr24_artifacts.zip")
    if not out_zip.is_absolute():
        out_zip = REPO_ROOT / out_zip

    cuda_avail = torch.cuda.is_available()
    gpu_desc = (
        f"{torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}"
        if cuda_avail
        else "CPU (AMP FP16 disabled on CPU fallback)"
    )
    logger.info(
        "Stage 2 DR24 Train | data=%s | physics=%s | device=%s | batch_size=%d | epochs=%d | ensemble=%d",
        resolved_data,
        phys_path or "compute-in-RAM",
        gpu_desc,
        batch_size,
        epochs,
        ensemble_size,
    )

    # Load entire dr24_5view.npz once into RAM for zero repeated disk I/O
    splits_cache = prepare_splits_cache(resolved_data, split_col="split", use_multiview=True)
    _audit_splits_cache(splits_cache, holdout_kepids)

    base_dir = art_dir / "baselines"
    astronet_dir = art_dir / "checkpoints/astronet"
    res2_dir = art_dir / "checkpoints/astroresnet_2view"
    res5_dir = art_dir / "checkpoints/astroresnet"
    eval_dir = art_dir / "evaluation"
    onnx_dir = art_dir / "onnx/astroresnet"

    # 1. Classical Baselines (Dummy, LogisticRegression 2-view, LightGBM physics)
    train_and_evaluate_baselines(
        h5_path=resolved_data,
        output_dir=base_dir,
        split_col="split",
        seed=seed,
        physics_parquet=phys_path,
        splits_cache=splits_cache,
    )

    # 2. Fixed AstroNet-1D 2-view (BatchNorm + LR/pos_weight sweep + Val threshold calibration)
    astronet_cfg = cfg_dir / "astronet_baseline.yaml"
    sweep_candidates = [
        {"lr": 1.0e-4, "use_pos_weight": False, "tag": "bn_unweighted_lr1e-4"},
        {"lr": 1.0e-4, "use_pos_weight": True, "tag": "bn_posweight_lr1e-4"},
        {"lr": 5.0e-5, "use_pos_weight": False, "tag": "bn_unweighted_lr5e-5"},
    ]
    best_cand = sweep_candidates[0]
    sweep_log: list[dict[str, Any]] = []
    if not skip_astronet_sweep:
        probe_epochs = min(int(epochs), 25)
        best_score = -1.0
        for cand in sweep_candidates:
            probe_dir = art_dir / f"checkpoints/_astronet_probe_{cand['tag']}"
            probe_meta = train_ensemble(
                config_path=astronet_cfg,
                h5_path=resolved_data,
                epochs_override=probe_epochs,
                ensemble_size_override=1,
                batch_size_override=batch_size,
                checkpoint_dir_override=probe_dir,
                lr_override=cand["lr"],
                use_pos_weight_override=cand["use_pos_weight"],
                min_epochs_override=min(8, probe_epochs),
                warmup_epochs_override=min(2, max(probe_epochs - 1, 0)),
                splits_cache=splits_cache,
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
            shutil.rmtree(probe_dir, ignore_errors=True)

    eff_astronet_epochs = (
        int(astronet_epochs)
        if astronet_epochs > 0
        else (int(epochs) + 5 if int(epochs) >= 35 else int(epochs))
    )
    train_ensemble(
        config_path=astronet_cfg,
        h5_path=resolved_data,
        epochs_override=eff_astronet_epochs,
        ensemble_size_override=ensemble_size,
        batch_size_override=batch_size,
        checkpoint_dir_override=astronet_dir,
        lr_override=best_cand["lr"],
        use_pos_weight_override=best_cand["use_pos_weight"],
        min_epochs_override=min(10, eff_astronet_epochs),
        warmup_epochs_override=min(2, max(eff_astronet_epochs - 1, 0)),
        splits_cache=splits_cache,
    )

    # 3. AstroResNet-1D (2-view: Global + Local)
    res2_meta = train_ensemble(
        config_path=cfg_dir / "astroresnet_2view.yaml",
        h5_path=resolved_data,
        epochs_override=epochs,
        ensemble_size_override=ensemble_size,
        batch_size_override=batch_size,
        checkpoint_dir_override=res2_dir,
        min_epochs_override=min(8, int(epochs)),
        warmup_epochs_override=min(2, max(int(epochs) - 1, 0)),
        splits_cache=splits_cache,
    )

    # 4. AstroResNet-1D (5-view: Global + Local + Odd + Even + Secondary)
    res5_meta = train_ensemble(
        config_path=cfg_dir / "astroresnet_multiview.yaml",
        h5_path=resolved_data,
        epochs_override=epochs,
        ensemble_size_override=ensemble_size,
        batch_size_override=batch_size,
        checkpoint_dir_override=res5_dir,
        min_epochs_override=min(8, int(epochs)),
        warmup_epochs_override=min(2, max(int(epochs) - 1, 0)),
        splits_cache=splits_cache,
    )

    # 5. Unified 6-model test report, bootstrap CIs, calibration summary, & curves
    pred_files = {
        "dummy_stratified": base_dir / "dummy_stratified_preds.npz",
        "logistic_regression_views": base_dir / "logistic_regression_views_preds.npz",
        "lightgbm_physics": base_dir / "lightgbm_physics_preds.npz",
        "astronet_1d": astronet_dir / "predictions.npz",
        "astroresnet_1d_2view": res2_dir / "predictions.npz",
        "astroresnet_1d": res5_dir / "predictions.npz",
    }
    report = generate_comparison_report(pred_files, eval_dir / "model_comparison.json", n_boot=n_boot)

    curve_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, npz_path in pred_files.items():
        if npz_path.exists():
            arr = np.load(npz_path)
            curve_inputs[name] = (arr["test_labels"], arr["test_probs"])
    plot_pr_roc_calibration(curve_inputs, eval_dir / "model_comparison_curves.png")

    # 6. ONNX Export + real-sample parity verification + holdout scoring
    winner_dir = res5_dir if res5_meta["val_pr_auc"] >= res2_meta["val_pr_auc"] else res2_dir
    winner_name = "astroresnet_1d" if winner_dir == res5_dir else "astroresnet_1d_2view"
    onnx_meta = export_ensemble_to_onnx(
        checkpoint_dir=winner_dir,
        output_dir=onnx_dir,
        opset=17,
        h5_path=resolved_data,
        parity_samples=512,
        test_data_override=splits_cache["test"],
    )
    holdout_preds = _score_showcase_holdout_onnx(onnx_dir, splits_cache.get("showcase_holdout"))

    elapsed_s = round(time.perf_counter() - t_start, 2)
    summary: dict[str, Any] = {
        "data_path": str(resolved_data),
        "device": gpu_desc,
        "amp_fp16": bool(cuda_avail),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "ensemble_size": int(ensemble_size),
        "elapsed_seconds": elapsed_s,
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
        "showcase_holdout_onnx": holdout_preds,
    }
    (art_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    bundled_zip = _package_artifacts_zip(
        art_dir,
        out_zip,
        include_astronet_weights=zip_include_astronet_weights,
    )
    summary["artifacts_zip"] = str(bundled_zip)
    summary["artifacts_zip_mb"] = round(bundled_zip.stat().st_size / (1024 * 1024), 2)
    (art_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Stage 2 complete in %.1fs | winner=%s | zip=%s (%.2f MB)",
        elapsed_s,
        winner_name,
        bundled_zip,
        summary["artifacts_zip_mb"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2 DR24 6-model ablation trainer & ONNX packager (Kaggle T4 / Colab / Local)."
    )
    parser.add_argument("--data-path", default=None, help="Path to dr24_5view.npz or multiview HDF5 archive.")
    parser.add_argument("--physics-parquet", default=None, help="Optional precomputed dr24_physics.parquet.")
    parser.add_argument("--output-dir", default="artifacts", help="Artifact output directory.")
    parser.add_argument("--zip-path", default=None, help="Output ZIP path (defaults to <output-dir>/dr24_artifacts.zip).")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--astronet-epochs", type=int, default=0)
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-astronet-sweep", action="store_true")
    parser.add_argument("--zip-include-astronet-weights", action="store_true")
    args = parser.parse_args()

    summary = run_dr24_train(
        data_path=args.data_path,
        physics_parquet=args.physics_parquet,
        output_dir=args.output_dir,
        zip_path=args.zip_path,
        config_dir=args.config_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        astronet_epochs=args.astronet_epochs,
        ensemble_size=args.ensemble_size,
        n_boot=args.n_boot,
        seed=args.seed,
        skip_astronet_sweep=args.skip_astronet_sweep,
        zip_include_astronet_weights=args.zip_include_astronet_weights,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
