"""Tests for standalone Kaggle Stage 1/2 scripts, NPZ RAM loader, and runner notebooks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_synthetic_record(tce_id: str, kepid: int, label: int, av_cls: str, split: str) -> dict:
    rng = np.random.default_rng(kepid + label)
    return {
        "tce_id": tce_id,
        "kepid": kepid,
        "label": label,
        "av_training_set": av_cls,
        "split": split,
        "random_tce_split": split,
        "tce_period": np.float32(5.5),
        "tce_duration": np.float32(2.5),
        "tce_depth": np.float32(500.0),
        "tce_model_snr": np.float32(15.0),
        "global_view": rng.normal(0.0, 0.05, 2001).astype(np.float32),
        "local_view": rng.normal(0.0, 0.05, 201).astype(np.float32),
        "odd_view": rng.normal(0.0, 0.05, 201).astype(np.float32),
        "even_view": rng.normal(0.0, 0.05, 201).astype(np.float32),
        "secondary_view": rng.normal(0.0, 0.05, 201).astype(np.float32),
    }


def test_kaggle_notebooks_valid_nbformat_and_no_modal() -> None:
    for nb_name in ("04_kaggle_dr24_extract.ipynb", "05_kaggle_dr24_train.ipynb"):
        nb_path = REPO_ROOT / "notebooks" / nb_name
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)

    for script_name in ("dr24_extract.py", "dr24_train.py"):
        src = (REPO_ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        assert "import modal" not in src
        assert "from modal" not in src


def test_extract_sharding_and_stratified_star_selection() -> None:
    from scripts.dr24_extract import _shard_kepids, select_target_kepids

    rows = [
        {"kepid": 11442793, "tce_id": "11442793_01", "split": "showcase_holdout", "label": 1},
        {"kepid": 4852528, "tce_id": "4852528_01", "split": "showcase_holdout", "label": 1},
        {"kepid": 11904151, "tce_id": "11904151_01", "split": "showcase_holdout", "label": 1},
    ]
    for i in range(40):
        split = "train" if i < 28 else ("val" if i < 34 else "test")
        label = 1 if (i % 3 == 0) else 0
        kepid = 100000 + i
        rows.append({"kepid": kepid, "tce_id": f"{kepid}_01", "split": split, "label": label})
        if i % 5 == 0:
            rows.append({"kepid": kepid, "tce_id": f"{kepid}_02", "split": split, "label": label})
    df = pd.DataFrame(rows)

    holdouts = [11442793, 4852528, 11904151]
    sub = select_target_kepids(df, mandatory_holdout_kepids=holdouts, max_stars=15, seed=42)
    assert sub["kepid"].nunique() == 15
    assert set(holdouts).issubset(set(sub["kepid"].unique()))
    for sp in ("train", "val", "test"):
        sp_labels = set(sub.loc[sub["split"] == sp, "label"].unique())
        assert sp_labels == {0, 1}, f"Split {sp} missing positive or negative class"

    s0 = set(_shard_kepids(sub, holdouts, shard_idx=0, num_shards=3))
    s1 = set(_shard_kepids(sub, holdouts, shard_idx=1, num_shards=3))
    s2 = set(_shard_kepids(sub, holdouts, shard_idx=2, num_shards=3))
    assert not (s0 & s1) and not (s0 & s2) and not (s1 & s2)
    assert s0 | s1 | s2 == set(sub["kepid"].unique())
    assert set(holdouts).issubset(s0)


def test_npz_shard_merge_ram_loader_and_zip_packaging(tmp_path: Path) -> None:
    from exoplanet_finder.data.dataset import load_h5_split, prepare_splits_cache
    from exoplanet_finder.data.mast_stream import merge_multiview_npz_shards, write_multiview_npz
    from scripts.dr24_extract import _audit_and_finalize
    from scripts.dr24_train import _package_artifacts_zip

    recs_a = [
        _make_synthetic_record("11442793_01", 11442793, 1, "PC", "showcase_holdout"),
        _make_synthetic_record("1001_01", 1001, 1, "PC", "train"),
        _make_synthetic_record("1002_01", 1002, 0, "AFP", "train"),
    ]
    recs_b = [
        _make_synthetic_record("1002_01", 1002, 0, "AFP", "train"),  # duplicate ID checks dedup
        _make_synthetic_record("2001_01", 2001, 1, "PC", "val"),
        _make_synthetic_record("2002_01", 2002, 0, "NTP", "val"),
        _make_synthetic_record("3001_01", 3001, 1, "PC", "test"),
        _make_synthetic_record("3002_01", 3002, 0, "AFP", "test"),
    ]

    sh0 = tmp_path / "shard_0.npz"
    sh1 = tmp_path / "shard_1.npz"
    write_multiview_npz(sh0, recs_a)
    write_multiview_npz(sh1, recs_b)

    merged_npz = tmp_path / "merged.npz"
    arrays = merge_multiview_npz_shards([sh0, sh1], merged_npz)
    assert len(arrays["tce_id"]) == 7

    out_dir = tmp_path / "stage1"
    out_dir.mkdir()
    manifest = _audit_and_finalize(arrays, out_dir, [11442793, 4852528, 11904151], stats_payload={})
    assert manifest["processed_tces"] == 7
    assert (out_dir / "dr24_5view.npz").exists()
    assert (out_dir / "dr24_metadata.parquet").exists()
    assert (out_dir / "dr24_physics.parquet").exists()

    cache = prepare_splits_cache(out_dir / "dr24_5view.npz", use_multiview=True)
    assert len(cache["train"]["label"]) == 2
    assert len(cache["val"]["label"]) == 2
    assert len(cache["test"]["label"]) == 2
    assert len(cache["showcase_holdout"]["label"]) == 1
    via_loader = load_h5_split(out_dir / "dr24_5view.npz", "test", use_multiview=True)
    assert np.array_equal(via_loader["kepid"], cache["test"]["kepid"])

    # Verify dr24_artifacts.zip excludes probe dirs and bloated astronet weights by default
    art = tmp_path / "artifacts"
    (art / "onnx/astroresnet").mkdir(parents=True)
    (art / "onnx/astroresnet/onnx_meta.json").write_text("{}", encoding="utf-8")
    (art / "checkpoints/astronet").mkdir(parents=True)
    (art / "checkpoints/astronet/member_00.pt").write_text("heavy", encoding="utf-8")
    (art / "checkpoints/astronet/ensemble_meta.json").write_text("{}", encoding="utf-8")
    (art / "checkpoints/_astronet_probe_tmp").mkdir(parents=True)
    (art / "checkpoints/_astronet_probe_tmp/junk.pt").write_text("tmp", encoding="utf-8")
    (art / "ablation_summary.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

    zpath = _package_artifacts_zip(art, tmp_path / "dr24_artifacts.zip", include_astronet_weights=False)
    import zipfile

    with zipfile.ZipFile(zpath, "r") as zf:
        names = set(zf.namelist())
    assert "onnx/astroresnet/onnx_meta.json" in names
    assert "checkpoints/astronet/ensemble_meta.json" in names
    assert "checkpoints/astronet/member_00.pt" not in names
    assert not any("_astronet_probe_" in n for n in names)
