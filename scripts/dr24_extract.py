"""Stage 1: Standalone platform-agnostic NASA Kepler DR24 5-view extractor (Kaggle CPU / Colab / Local).

Deduplicates the 15,737 labeled DR24 TCEs by `kepid` (9,865 unique stars), streams light curves
directly in memory from public anonymous AWS Open Data (`s3://stpubdata`) with STScI HTTPS fallback
(zero raw FITS persisted on disk), writes resumable checkpoint shards, verifies zero NaN/Inf views
and strict `kepid`-grouped holdout isolation (Kepler-90, Kepler-80, Kepler-10), and writes:
  - dr24_5view.npz (~177 MB uncompressed float32 5-view arrays + aligned metadata)
  - dr24_metadata.parquet (catalog + split metadata aligned row-for-row)
  - dr24_physics.parquet (light-curve-derived physics features for LightGBM)
  - dr24_extract_manifest.json (throughput, retry/failure counts, split audit)
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

logger = logging.getLogger("dr24_extract")


def select_target_kepids(
    splits_df: pd.DataFrame,
    mandatory_holdout_kepids: list[int],
    max_stars: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    """Select all labeled DR24 stars or a leakage-free stratified star subset preserving splits."""
    allowed = splits_df.loc[splits_df["split"].isin(["train", "val", "test", "showcase_holdout"])].copy()
    if max_stars <= 0 or max_stars >= int(allowed["kepid"].nunique()):
        return allowed.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    holdout_set = [int(k) for k in mandatory_holdout_kepids if int(k) in set(allowed["kepid"].unique())]
    selected_kepids: list[int] = list(holdout_set[: min(len(holdout_set), max_stars)])
    remaining = max(0, int(max_stars) - len(selected_kepids))

    if remaining > 0:
        pool = allowed.loc[allowed["split"].isin(["train", "val", "test"])].copy()
        star_meta = (
            pool.groupby("kepid", as_index=True)
            .agg(split=("split", "first"), label=("label", "max"))
        )
        # Guarantee at least 1 PC and 1 non-PC star in val and test when budget permits
        quotas = {
            "val": max(2, int(round(remaining * 0.12))) if remaining >= 9 else 1,
            "test": max(2, int(round(remaining * 0.12))) if remaining >= 9 else 1,
        }
        quotas["train"] = max(1, remaining - quotas["val"] - quotas["test"])

        picked: list[int] = []
        for split_name in ("val", "test", "train"):
            q = quotas[split_name]
            sub = star_meta.loc[star_meta["split"] == split_name]
            pos = sub.index[sub["label"] == 1].to_numpy(dtype=np.int64)
            neg = sub.index[sub["label"] == 0].to_numpy(dtype=np.int64)
            rng.shuffle(pos)
            rng.shuffle(neg)
            # Interleave positive and negative stars cleanly so small subsets keep both classes
            split_pick: list[int] = []
            pi = ni = 0
            want_pos = max(1, int(round(q * 0.35)))
            while len(split_pick) < q and (pi < len(pos) or ni < len(neg)):
                if pi < len(pos) and (len([x for x in split_pick if x in set(pos)]) < want_pos or ni >= len(neg)):
                    split_pick.append(int(pos[pi]))
                    pi += 1
                elif ni < len(neg):
                    split_pick.append(int(neg[ni]))
                    ni += 1
            picked.extend(split_pick)

        selected_kepids.extend(picked[:remaining])

    keep_set = set(selected_kepids)
    return allowed.loc[allowed["kepid"].isin(keep_set)].sort_values(["kepid", "tce_id"]).reset_index(drop=True)


def _shard_kepids(
    target_df: pd.DataFrame,
    mandatory_holdout_kepids: list[int],
    shard_idx: int,
    num_shards: int,
) -> list[int]:
    """Deterministically partition deduplicated kepids across shards without splitting any star."""
    if num_shards <= 1:
        return sorted(int(k) for k in target_df["kepid"].unique())
    if shard_idx < 0 or shard_idx >= num_shards:
        raise ValueError(f"Invalid --shard-idx={shard_idx} for --num-shards={num_shards}")

    all_kepids = sorted(int(k) for k in target_df["kepid"].unique())
    holdouts = {int(k) for k in mandatory_holdout_kepids}
    # Pin holdout stars to shard 0 and evenly stride all remaining stars across shards
    non_holdout = [k for k in all_kepids if k not in holdouts]
    shard_list = [k for i, k in enumerate(non_holdout) if i % num_shards == shard_idx]
    if shard_idx == 0:
        shard_list = sorted(set(shard_list) | (holdouts & set(all_kepids)))
    return shard_list


def _audit_and_finalize(
    arrays: dict[str, np.ndarray],
    out_dir: Path,
    holdout_kepids: list[int],
    stats_payload: dict[str, Any],
    require_all_splits: bool = True,
) -> dict[str, Any]:
    """Verify zero NaNs and strict kepid isolation, then emit NPZ, Parquet, and manifest."""
    from exoplanet_finder.data.mast_stream import (
        VIEW_KEYS,
        build_metadata_table_from_arrays,
        build_physics_table_from_arrays,
        write_multiview_npz,
    )
    from exoplanet_finder.data.splits import assert_no_kepid_leakage

    non_finite = {
        vk: int((~np.isfinite(arrays[vk])).sum())
        for vk in VIEW_KEYS
    }
    if any(v > 0 for v in non_finite.values()):
        raise AssertionError(f"Non-finite view entries detected: {non_finite}")

    meta_df = build_metadata_table_from_arrays(arrays)
    if require_all_splits:
        assert_no_kepid_leakage(meta_df, holdout_kepids, split_col="split")

    npz_path = out_dir / "dr24_5view.npz"
    meta_path = out_dir / "dr24_metadata.parquet"
    phys_path = out_dir / "dr24_physics.parquet"
    manifest_path = out_dir / "dr24_extract_manifest.json"

    write_multiview_npz(npz_path, arrays)
    meta_df.to_parquet(meta_path, index=False)
    build_physics_table_from_arrays(arrays, phys_path)

    split_counts = {str(k): int(v) for k, v in meta_df["split"].value_counts().items()}
    class_counts = {str(k): int(v) for k, v in meta_df["av_training_set"].value_counts().items()}
    test_cls = {
        str(k): int(v)
        for k, v in meta_df.loc[meta_df["split"] == "test", "av_training_set"].value_counts().items()
    }
    holdout_splits = (
        meta_df.loc[meta_df["kepid"].isin(holdout_kepids), ["kepid", "split"]]
        .drop_duplicates()
        .to_dict("records")
    )

    manifest = {
        **stats_payload,
        "processed_tces": int(len(meta_df)),
        "unique_stars": int(meta_df["kepid"].nunique()),
        "non_finite_counts": non_finite,
        "holdout_isolation_verified": holdout_splits,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "test_class_counts": test_cls,
        "npz_path": str(npz_path),
        "npz_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
        "metadata_parquet_path": str(meta_path),
        "metadata_parquet_mb": round(meta_path.stat().st_size / (1024 * 1024), 2),
        "physics_parquet_path": str(phys_path),
        "physics_parquet_mb": round(phys_path.stat().st_size / (1024 * 1024), 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_dr24_extract(
    config_path: str | Path = "configs/data.yaml",
    output_dir: str | Path = "data/processed/dr24_stage1",
    workers: int = 12,
    max_stars: int = 0,
    max_quarters: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
    checkpoint_every: int = 100,
    source: str = "auto",
    resume: bool = True,
    merge_only: bool = False,
) -> dict[str, Any]:
    """Stream deduplicated Kepler DR24 light curves and write 5-view NPZ + metadata Parquet."""
    from tqdm import tqdm

    from exoplanet_finder.data.mast_stream import (
        MAX_CONCURRENT_WORKERS,
        merge_multiview_npz_shards,
        process_single_star_tces,
        read_multiview_npz,
        record_from_views,
        write_multiview_npz,
    )
    from exoplanet_finder.utils import load_yaml, setup_logging

    setup_logging()
    cfg_p = Path(config_path)
    if not cfg_p.is_absolute():
        cfg_p = REPO_ROOT / cfg_p
    cfg = load_yaml(cfg_p)

    splits_path = Path(cfg["paths"]["catalog_splits"])
    if not splits_path.is_absolute():
        splits_path = REPO_ROOT / splits_path
    splits_df = pd.read_parquet(splits_path)

    holdout_kepids = [int(k) for k in cfg["splits"]["mandatory_holdout_kepids"]]
    target_df = select_target_kepids(
        splits_df,
        mandatory_holdout_kepids=holdout_kepids,
        max_stars=max_stars,
        seed=int(cfg.get("seed", 42)),
    )

    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = out_dir / "checkpoints"
    shards_dir = out_dir / "shards"
    if not resume:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        if num_shards <= 1:
            shutil.rmtree(shards_dir, ignore_errors=True)
            for fname in ("dr24_5view.npz", "dr24_metadata.parquet", "dr24_physics.parquet", "dr24_extract_manifest.json"):
                (out_dir / fname).unlink(missing_ok=True)
        else:
            shard_file = shards_dir / f"shard_{shard_idx:02d}_of_{num_shards:02d}.npz"
            shard_file.unlink(missing_ok=True)
            shard_file.with_suffix(".manifest.json").unlink(missing_ok=True)

    if merge_only:
        shard_files = sorted(shards_dir.glob(f"shard_*_of_{num_shards:02d}.npz"))
        if len(shard_files) != num_shards:
            raise FileNotFoundError(
                f"Expected {num_shards} shard files in {shards_dir}, found {len(shard_files)}"
            )
        merged_arrays = merge_multiview_npz_shards(shard_files, out_dir / "dr24_5view.npz")
        return _audit_and_finalize(
            merged_arrays,
            out_dir,
            holdout_kepids,
            stats_payload={"merged_from_shards": len(shard_files)},
            require_all_splits=True,
        )

    shard_kepids = _shard_kepids(target_df, holdout_kepids, shard_idx=shard_idx, num_shards=num_shards)
    shard_df = target_df.loc[target_df["kepid"].isin(set(shard_kepids))].copy()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"shard_{shard_idx:02d}_batch_"
    existing_batches = sorted(ckpt_dir.glob(f"{prefix}*.npz"))
    done_kepids: set[int] = set()
    if resume:
        for bp in existing_batches:
            arr = read_multiview_npz(bp)
            done_kepids.update(int(k) for k in np.unique(arr["kepid"]))
        final_npz = (
            shards_dir / f"shard_{shard_idx:02d}_of_{num_shards:02d}.npz"
            if num_shards > 1
            else (out_dir / "dr24_5view.npz")
        )
        if final_npz.exists():
            arr = read_multiview_npz(final_npz)
            done_kepids.update(int(k) for k in np.unique(arr["kepid"]))

    pending_groups: list[tuple[int, pd.DataFrame]] = [
        (int(kepid), grp.copy())
        for kepid, grp in shard_df.groupby("kepid", sort=True)
        if int(kepid) not in done_kepids
    ]

    eff_workers = max(1, min(int(workers), MAX_CONCURRENT_WORKERS))
    if workers > MAX_CONCURRENT_WORKERS:
        logger.warning("Capping workers from %d to %d.", workers, MAX_CONCURRENT_WORKERS)
    q_cap = int(max_quarters) if max_quarters and max_quarters > 0 else None

    logger.info(
        "Stage 1 DR24 Extract | shard %d/%d | total_shard_stars=%d | pending_stars=%d (%d TCEs) | "
        "workers=%d | source=%s | max_quarters=%s",
        shard_idx + 1,
        num_shards,
        len(shard_kepids),
        len(pending_groups),
        sum(len(g) for _, g in pending_groups),
        eff_workers,
        source,
        q_cap,
    )

    t0 = time.perf_counter()
    downloaded_stars = 0
    failed_stars: list[dict[str, Any]] = []
    skipped_tces = 0
    buffer_records: list[dict[str, Any]] = []
    buffered_stars = 0
    next_batch_idx = len(existing_batches)

    if pending_groups:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            future_map = {
                pool.submit(
                    process_single_star_tces,
                    kepid,
                    grp,
                    cfg["preprocessing"],
                    None,
                    True,
                    q_cap,
                    source,
                    False,
                ): (kepid, len(grp))
                for kepid, grp in pending_groups
            }
            for fut in tqdm(
                as_completed(future_map),
                total=len(future_map),
                desc=f"Extract DR24 shard {shard_idx + 1}/{num_shards}",
            ):
                kepid, n_tces = future_map[fut]
                try:
                    processed = fut.result()
                    downloaded_stars += 1
                    buffered_stars += 1
                    for row_dict, views in processed:
                        buffer_records.append(record_from_views(row_dict, views))
                except Exception as exc:
                    skipped_tces += n_tces
                    failed_stars.append({"kepid": kepid, "n_tces": n_tces, "error": str(exc)})
                    logger.warning("Skipping KIC %s (%d TCEs): %s", kepid, n_tces, exc)

                if buffered_stars >= max(1, int(checkpoint_every)) and buffer_records:
                    bp = ckpt_dir / f"{prefix}{next_batch_idx:04d}.npz"
                    write_multiview_npz(bp, buffer_records)
                    existing_batches.append(bp)
                    buffer_records.clear()
                    buffered_stars = 0
                    next_batch_idx += 1

        if buffer_records:
            bp = ckpt_dir / f"{prefix}{next_batch_idx:04d}.npz"
            write_multiview_npz(bp, buffer_records)
            existing_batches.append(bp)
            buffer_records.clear()

    elapsed_s = max(time.perf_counter() - t0, 1e-3)

    if num_shards > 1:
        shards_dir.mkdir(parents=True, exist_ok=True)
        shard_out = shards_dir / f"shard_{shard_idx:02d}_of_{num_shards:02d}.npz"
        merge_inputs = list(existing_batches)
        if resume and shard_out.exists():
            merge_inputs.insert(0, shard_out)
        if not merge_inputs:
            sample_err = failed_stars[0]["error"] if failed_stars else "unknown"
            raise RuntimeError(
                f"Shard {shard_idx} produced 0 records ({len(failed_stars)}/{len(shard_kepids)} stars failed; "
                f"first error: {sample_err})"
            )
        shard_arrays = merge_multiview_npz_shards(merge_inputs, shard_out)
        for bp in existing_batches:
            bp.unlink(missing_ok=True)

        shard_manifest = {
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "target_stars_in_shard": len(shard_kepids),
            "downloaded_stars": downloaded_stars,
            "failed_stars": len(failed_stars),
            "skipped_tces": skipped_tces,
            "shard_tces": int(len(shard_arrays["tce_id"])),
            "elapsed_s": round(elapsed_s, 2),
            "stars_per_sec": round(downloaded_stars / elapsed_s, 3),
            "failed_star_samples": failed_stars[:50],
        }
        shard_out.with_suffix(".manifest.json").write_text(json.dumps(shard_manifest, indent=2), encoding="utf-8")

        completed_shards = sorted(shards_dir.glob(f"shard_*_of_{num_shards:02d}.npz"))
        if len(completed_shards) < num_shards:
            logger.info(
                "Saved shard %d/%d (%d TCEs) to %s. Complete remaining shards then run with --merge-only.",
                shard_idx + 1,
                num_shards,
                int(len(shard_arrays["tce_id"])),
                shard_out,
            )
            return shard_manifest

        merged_arrays = merge_multiview_npz_shards(completed_shards, out_dir / "dr24_5view.npz")
        return _audit_and_finalize(
            merged_arrays,
            out_dir,
            holdout_kepids,
            stats_payload={
                "num_shards": num_shards,
                "downloaded_stars_last_run": downloaded_stars,
                "failed_stars_last_run": len(failed_stars),
                "skipped_tces_last_run": skipped_tces,
                "elapsed_s_last_run": round(elapsed_s, 2),
                "stars_per_sec_last_run": round(downloaded_stars / elapsed_s, 3),
                "failed_star_samples": failed_stars[:50],
            },
            require_all_splits=True,
        )

    final_npz = out_dir / "dr24_5view.npz"
    merge_inputs = list(existing_batches)
    if resume and final_npz.exists():
        merge_inputs.insert(0, final_npz)
    if not merge_inputs:
        sample_err = failed_stars[0]["error"] if failed_stars else "unknown"
        raise RuntimeError(
            f"Extraction produced 0 records ({len(failed_stars)}/{len(shard_kepids)} stars failed; "
            f"first error: {sample_err})"
        )
    merged_arrays = merge_multiview_npz_shards(merge_inputs, final_npz)
    manifest = _audit_and_finalize(
        merged_arrays,
        out_dir,
        holdout_kepids,
        stats_payload={
            "catalog_total_tces": int(len(splits_df)),
            "catalog_unique_kepids": int(splits_df["kepid"].nunique()),
            "target_stars": int(target_df["kepid"].nunique()),
            "target_tces": int(len(target_df)),
            "downloaded_stars": downloaded_stars,
            "failed_stars": len(failed_stars),
            "skipped_tces": skipped_tces,
            "elapsed_s": round(elapsed_s, 2),
            "stars_per_sec": round(downloaded_stars / elapsed_s, 3),
            "failed_star_samples": failed_stars[:50],
        },
        require_all_splits=True,
    )
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    logger.info(
        "Stage 1 complete: %d TCEs (%d stars) -> %s (%.2f MB) + %s",
        manifest["processed_tces"],
        manifest["unique_stars"],
        manifest["npz_path"],
        manifest["npz_mb"],
        manifest["metadata_parquet_path"],
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1 DR24 streaming extraction to resumable 5-view NPZ + metadata Parquet."
    )
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--output-dir", default="data/processed/dr24_stage1")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-stars", type=int, default=0, help="0 streams all 9,865 DR24 stars; set e.g. 50 for smoke tests.")
    parser.add_argument("--max-quarters", type=int, default=0, help="0 streams all Q0-Q17 quarters per star.")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=100, help="Flush intermediate NPZ checkpoint every N stars.")
    parser.add_argument("--source", choices=["auto", "s3", "stsci"], default="auto")
    parser.add_argument("--no-resume", action="store_true", help="Clear existing shard checkpoints and restart from scratch.")
    parser.add_argument("--merge-only", action="store_true", help="Merge completed shard_*.npz files in output-dir/shards.")
    args = parser.parse_args()

    manifest = run_dr24_extract(
        config_path=args.config,
        output_dir=args.output_dir,
        workers=args.workers,
        max_stars=args.max_stars,
        max_quarters=args.max_quarters,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        checkpoint_every=args.checkpoint_every,
        source=args.source,
        resume=not args.no_resume,
        merge_only=args.merge_only,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
