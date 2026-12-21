"""PyTorch Dataset for Kepler light-curve views with physics-preserving online augmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def _decode_str_array(arr: np.ndarray) -> np.ndarray:
    return np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])


def load_multiview_archive(data_path: str | Path) -> dict[str, Any]:
    """Load an entire `.npz` or `.h5` multi-view dataset directly into RAM."""
    path = Path(data_path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        archive: dict[str, Any] = {}
        with np.load(path, allow_pickle=False) as npz:
            for key in npz.files:
                val = npz[key]
                if key in {"tce_id", "av_training_set", "split", "random_tce_split"}:
                    archive[key] = _decode_str_array(val)
                elif key in {"kepid", "label"}:
                    archive[key] = val.astype(np.int64)
                else:
                    archive[key] = val.astype(np.float32)
        archive["has_multiview"] = bool("odd_view" in archive and "even_view" in archive and "secondary_view" in archive)
        return archive

    with h5py.File(path, "r") as hf:
        has_mv = bool(hf.attrs.get("has_multiview", False)) and "odd_view" in hf
        archive = {
            "tce_id": _decode_str_array(hf["tce_id"][:]),
            "kepid": hf["kepid"][:].astype(np.int64),
            "label": hf["label"][:].astype(np.int64),
            "av_training_set": _decode_str_array(hf["av_training_set"][:]),
            "split": _decode_str_array(hf["split"][:]),
            "global_view": hf["global_view"][:].astype(np.float32),
            "local_view": hf["local_view"][:].astype(np.float32),
            "has_multiview": has_mv,
        }
        if "random_tce_split" in hf:
            archive["random_tce_split"] = _decode_str_array(hf["random_tce_split"][:])
        for opt_col in ["tce_period", "tce_duration", "tce_depth", "tce_model_snr"]:
            if opt_col in hf:
                archive[opt_col] = hf[opt_col][:].astype(np.float32)
        if has_mv:
            archive["odd_view"] = hf["odd_view"][:].astype(np.float32)
            archive["even_view"] = hf["even_view"][:].astype(np.float32)
            archive["secondary_view"] = hf["secondary_view"][:].astype(np.float32)
    return archive


def slice_split_from_archive(
    archive: dict[str, Any],
    split_name: str,
    split_col: str = "split",
    use_multiview: bool = True,
) -> dict[str, Any]:
    """Slice a single split (train/val/test) from an in-RAM dataset archive."""
    splits = np.asarray(archive[split_col])
    idx = np.where(splits == split_name)[0]
    has_mv = bool(archive.get("has_multiview", False)) and "odd_view" in archive
    out: dict[str, Any] = {
        "tce_id": np.asarray(archive["tce_id"])[idx],
        "kepid": np.asarray(archive["kepid"], dtype=np.int64)[idx],
        "label": np.asarray(archive["label"], dtype=np.int64)[idx],
        "av_training_set": np.asarray(archive["av_training_set"])[idx],
        "global_view": np.asarray(archive["global_view"], dtype=np.float32)[idx],
        "local_view": np.asarray(archive["local_view"], dtype=np.float32)[idx],
        "has_multiview": has_mv and use_multiview,
    }
    for opt_col in ["tce_period", "tce_duration", "tce_depth", "tce_model_snr"]:
        if opt_col in archive:
            out[opt_col] = np.asarray(archive[opt_col], dtype=np.float32)[idx]
    if has_mv and use_multiview:
        out["odd_view"] = np.asarray(archive["odd_view"], dtype=np.float32)[idx]
        out["even_view"] = np.asarray(archive["even_view"], dtype=np.float32)[idx]
        out["secondary_view"] = np.asarray(archive["secondary_view"], dtype=np.float32)[idx]
    return out


def prepare_splits_cache(
    data_path: str | Path,
    split_col: str = "split",
    use_multiview: bool = True,
    split_names: tuple[str, ...] = ("train", "val", "test", "showcase_holdout"),
) -> dict[str, dict[str, Any]]:
    """Load an `.npz` or `.h5` archive once into RAM and pre-slice all splits."""
    archive = load_multiview_archive(data_path)
    return {
        name: slice_split_from_archive(archive, name, split_col=split_col, use_multiview=use_multiview)
        for name in split_names
    }


def load_h5_split(
    h5_path: str | Path,
    split_name: str,
    split_col: str = "split",
    use_multiview: bool = True,
) -> dict[str, Any]:
    """Load one split (train/val/test) into compact float32 NumPy arrays from `.h5` or `.npz`."""
    path = Path(h5_path)
    if path.suffix.lower() == ".npz":
        archive = load_multiview_archive(path)
        return slice_split_from_archive(archive, split_name, split_col=split_col, use_multiview=use_multiview)

    with h5py.File(path, "r") as hf:
        raw_splits = np.asarray(
            [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in hf[split_col][:]]
        )
        mask = raw_splits == split_name
        idx = np.where(mask)[0]

        has_mv = bool(hf.attrs.get("has_multiview", False)) and "odd_view" in hf
        out: dict[str, Any] = {
            "tce_id": np.asarray(
                [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["tce_id"][idx]]
            ),
            "kepid": hf["kepid"][idx].astype(np.int64),
            "label": hf["label"][idx].astype(np.int64),
            "av_training_set": np.asarray(
                [
                    x.decode("utf-8") if isinstance(x, bytes) else str(x)
                    for x in hf["av_training_set"][idx]
                ]
            ),
            "global_view": hf["global_view"][idx].astype(np.float32),
            "local_view": hf["local_view"][idx].astype(np.float32),
            "has_multiview": has_mv and use_multiview,
        }
        for opt_col in ["tce_period", "tce_duration", "tce_depth", "tce_model_snr"]:
            if opt_col in hf:
                out[opt_col] = hf[opt_col][idx].astype(np.float32)
        if has_mv and use_multiview:
            out["odd_view"] = hf["odd_view"][idx].astype(np.float32)
            out["even_view"] = hf["even_view"][idx].astype(np.float32)
            out["secondary_view"] = hf["secondary_view"][idx].astype(np.float32)
    return out


class ExoplanetViewDataset(Dataset):
    """In-memory PyTorch Dataset supporting Dual-View and Multi-View 1D CNN training.

    Online train-only augmentations:
      - Joint horizontal time-reversal (p = reverse_prob), mirroring Shallue & Vanderburg (2018).
      - Optional small phase jitter (+/- phase_jitter_bins) on local/odd/even/secondary views.
      - Optional mild Gaussian flux noise.
    """

    def __init__(
        self,
        data: dict[str, Any],
        is_train: bool = False,
        reverse_prob: float = 0.5,
        phase_jitter_bins: int = 0,
        gaussian_noise_std: float = 0.0,
        use_multiview: bool = False,
    ) -> None:
        self.global_view = np.nan_to_num(data["global_view"], nan=0.0, posinf=0.0, neginf=0.0)
        self.local_view = np.nan_to_num(data["local_view"], nan=0.0, posinf=0.0, neginf=0.0)
        self.labels = data["label"].astype(np.float32)
        self.use_multiview = bool(use_multiview and data.get("has_multiview", False))
        if self.use_multiview:
            self.odd_view = np.nan_to_num(data["odd_view"], nan=0.0, posinf=0.0, neginf=0.0)
            self.even_view = np.nan_to_num(data["even_view"], nan=0.0, posinf=0.0, neginf=0.0)
            self.secondary_view = np.nan_to_num(
                data["secondary_view"], nan=0.0, posinf=0.0, neginf=0.0
            )
        else:
            self.odd_view = None
            self.even_view = None
            self.secondary_view = None

        self.is_train = is_train
        self.reverse_prob = float(reverse_prob) if is_train else 0.0
        self.phase_jitter_bins = int(phase_jitter_bins) if is_train else 0
        self.gaussian_noise_std = float(gaussian_noise_std) if is_train else 0.0

    def __len__(self) -> int:
        return len(self.labels)

    def _augment_1d(
        self, arr: np.ndarray, flip: bool, shift: int, add_noise: bool
    ) -> np.ndarray:
        x = arr.copy()
        if flip:
            x = x[::-1].copy()
        if shift != 0:
            x = np.roll(x, shift)
        if add_noise and self.gaussian_noise_std > 0.0:
            x = x + np.random.normal(0.0, self.gaussian_noise_std, size=x.shape).astype(np.float32)
        return x

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        flip = self.is_train and (np.random.rand() < self.reverse_prob)
        shift = (
            int(np.random.randint(-self.phase_jitter_bins, self.phase_jitter_bins + 1))
            if self.phase_jitter_bins > 0
            else 0
        )

        g = self._augment_1d(self.global_view[idx], flip=flip, shift=0, add_noise=self.is_train)
        loc = self._augment_1d(self.local_view[idx], flip=flip, shift=shift, add_noise=self.is_train)

        item: dict[str, torch.Tensor] = {
            "global_view": torch.from_numpy(g[None, :]),  # [1, 2001]
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }

        if self.use_multiview and self.odd_view is not None and self.even_view is not None:
            odd = self._augment_1d(self.odd_view[idx], flip=flip, shift=shift, add_noise=self.is_train)
            even = self._augment_1d(self.even_view[idx], flip=flip, shift=shift, add_noise=self.is_train)
            # Randomly swap odd/even channels (order of odd vs even orbit index is arbitrary)
            if self.is_train and np.random.rand() < 0.5:
                odd, even = even, odd
            local_stack = np.stack([loc, odd, even], axis=0)  # [3, 201]
            sec = self._augment_1d(
                self.secondary_view[idx], flip=flip, shift=shift, add_noise=self.is_train
            )
            item["local_view"] = torch.from_numpy(local_stack)
            item["secondary_view"] = torch.from_numpy(sec[None, :])  # [1, 201]
        else:
            item["local_view"] = torch.from_numpy(loc[None, :])  # [1, 201]

        return item
