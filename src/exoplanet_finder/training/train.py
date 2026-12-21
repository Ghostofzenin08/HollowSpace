"""Hardware-agnostic PyTorch ensemble trainer with early stopping and temperature scaling."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from exoplanet_finder.data.dataset import ExoplanetViewDataset, load_h5_split
from exoplanet_finder.evaluation.metrics import (
    compute_calibration_summary,
    compute_classification_metrics,
)
from exoplanet_finder.models.ensemble import (
    apply_temperature,
    build_model,
    find_optimal_f1_threshold,
    fit_platt_scaling,
    fit_temperature_scaling,
)
from exoplanet_finder.training.losses import build_loss
from exoplanet_finder.utils import get_device, load_yaml, set_seed, setup_logging

logger = logging.getLogger(__name__)


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return raw logits and integer labels."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for batch in loader:
        g = batch["global_view"].to(device)
        loc = batch["local_view"].to(device)
        sec = batch.get("secondary_view")
        if sec is not None:
            sec = sec.to(device)
        logits = model(g, loc, sec)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(batch["label"].numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels).astype(np.int64)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_schedule: str,
    epochs: int,
    warmup_epochs: int,
) -> tuple[Any, str]:
    schedule_name = lr_schedule.lower()
    if schedule_name == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
        )
        return sched, "plateau"

    warm = max(0, min(int(warmup_epochs), max(epochs - 1, 0)))
    if warm > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warm
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs - warm, 1), eta_min=1e-6
        )
        sched = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warm]
        )
        return sched, "step"
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )
    return sched, "step"


def train_single_member(
    cfg: dict[str, Any],
    train_data: dict[str, Any],
    val_data: dict[str, Any],
    seed: int,
    device: torch.device,
    checkpoint_path: Path,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train one seeded 1D CNN member with warmup/cosine LR and Val PR-AUC early stopping."""
    set_seed(seed)
    model_cfg = dict(cfg["model"])
    aug_cfg = cfg.get("augmentation", {})
    tr_cfg = cfg["training"]

    use_mv = bool(model_cfg.get("use_multiview", False) and train_data.get("has_multiview", False))
    model_cfg["use_multiview"] = use_mv

    train_ds = ExoplanetViewDataset(
        train_data,
        is_train=True,
        reverse_prob=float(aug_cfg.get("reverse_prob", 0.5)),
        phase_jitter_bins=int(aug_cfg.get("phase_jitter_bins", 0)),
        gaussian_noise_std=float(aug_cfg.get("gaussian_noise_std", 0.0)),
        use_multiview=use_mv,
    )
    val_ds = ExoplanetViewDataset(val_data, is_train=False, use_multiview=use_mv)

    pin_mem = device.type == "cuda"
    batch_size = min(int(tr_cfg.get("batch_size", 64)), max(4, len(train_ds)))
    drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size) == 1
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=max(64, batch_size), shuffle=False, pin_memory=pin_mem)

    model = build_model(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    pos_weight = None
    if bool(tr_cfg.get("use_pos_weight", False)):
        pos_rate = float(np.mean(train_data["label"]))
        raw_pw = (1.0 - pos_rate) / max(pos_rate, 1e-4)
        pw_mode = str(tr_cfg.get("pos_weight_mode", "linear")).lower()
        pw_scale = float(tr_cfg.get("pos_weight_scale", 1.0))
        pos_weight = (float(np.sqrt(raw_pw)) if pw_mode == "sqrt" else raw_pw) * pw_scale
    criterion = build_loss(tr_cfg.get("loss", "bce"), pos_weight=pos_weight).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(tr_cfg.get("weight_decay", 0.0)),
    )
    epochs = int(tr_cfg.get("epochs", 40))
    min_epochs = min(int(tr_cfg.get("min_epochs", 1)), epochs)
    warmup_epochs = int(tr_cfg.get("warmup_epochs", 0))
    lr_schedule = str(tr_cfg.get("lr_schedule", "cosine"))
    scheduler, sched_kind = _build_scheduler(optimizer, lr_schedule, epochs, warmup_epochs)
    patience = int(tr_cfg.get("early_stopping_patience", 8))

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_ap = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for batch in train_loader:
            g = batch["global_view"].to(device)
            loc = batch["local_view"].to(device)
            sec = batch.get("secondary_view")
            if sec is not None:
                sec = sec.to(device)
            y = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(g, loc, sec)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        train_loss = running_loss / max(n_seen, 1)

        val_logits, val_labels = predict_loader(model, val_loader, device)
        val_probs = apply_temperature(val_logits, 1.0)
        val_ap = float(average_precision_score(val_labels, val_probs)) if len(np.unique(val_labels)) > 1 else 0.0
        val_auc = float(roc_auc_score(val_labels, val_probs)) if len(np.unique(val_labels)) > 1 else 0.5

        if sched_kind == "plateau":
            scheduler.step(val_ap)
        else:
            scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": train_loss,
                "val_pr_auc": val_ap,
                "val_roc_auc": val_auc,
            }
        )

        if val_ap > best_val_ap + 1e-5:
            best_val_ap = val_ap
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            logger.info(
                "Seed %d | epoch %d/%d | loss=%.4f | val_PR_AUC=%.4f | best_ep=%d (%.4f)",
                seed,
                epoch,
                epochs,
                train_loss,
                val_ap,
                best_epoch,
                best_val_ap,
            )

        if epoch >= min_epochs and epochs_without_improve >= patience:
            logger.info("Seed %d early stopped at epoch %d (best Val PR-AUC=%.4f)", seed, epoch, best_val_ap)
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return model, {
        "seed": seed,
        "n_params": n_params,
        "pos_weight_used": float(pos_weight) if pos_weight is not None else None,
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_ap,
        "history": history,
    }


def _resolve_training_config(
    config_path: str | Path,
    epochs_override: int | None = None,
    ensemble_size_override: int | None = None,
    batch_size_override: int | None = None,
    patience_override: int | None = None,
    lr_override: float | None = None,
    use_pos_weight_override: bool | None = None,
    pos_weight_scale_override: float | None = None,
    min_epochs_override: int | None = None,
    warmup_epochs_override: int | None = None,
    lr_schedule_override: str | None = None,
    calibration_override: str | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    if epochs_override is not None:
        cfg["training"]["epochs"] = int(epochs_override)
    if ensemble_size_override is not None:
        cfg["training"]["ensemble_size"] = int(ensemble_size_override)
    if batch_size_override is not None:
        cfg["training"]["batch_size"] = int(batch_size_override)
    if patience_override is not None:
        cfg["training"]["early_stopping_patience"] = int(patience_override)
    if lr_override is not None:
        cfg["training"]["learning_rate"] = float(lr_override)
    if use_pos_weight_override is not None:
        cfg["training"]["use_pos_weight"] = bool(use_pos_weight_override)
    if pos_weight_scale_override is not None:
        cfg["training"]["pos_weight_scale"] = float(pos_weight_scale_override)
    if min_epochs_override is not None:
        cfg["training"]["min_epochs"] = int(min_epochs_override)
    if warmup_epochs_override is not None:
        cfg["training"]["warmup_epochs"] = int(warmup_epochs_override)
    if lr_schedule_override is not None:
        cfg["training"]["lr_schedule"] = str(lr_schedule_override)
    if calibration_override is not None:
        cfg["training"]["calibration"] = str(calibration_override)
    return cfg


def _finalize_ensemble_artifacts(
    cfg: dict[str, Any],
    ckpt_dir: Path,
    ckpt_names: list[str],
    member_summaries: list[dict[str, Any]],
    val_logits_list: list[np.ndarray],
    test_logits_list: list[np.ndarray],
    val_data: dict[str, Any],
    test_data: dict[str, Any],
    split_col: str,
) -> dict[str, Any]:
    v_labels = np.asarray(val_data["label"], dtype=np.int64)
    t_labels = np.asarray(test_data["label"], dtype=np.int64)
    mean_val_logits = np.mean(np.stack(val_logits_list, axis=0), axis=0)
    mean_test_logits = np.mean(np.stack(test_logits_list, axis=0), axis=0)

    cal_req = str(cfg["training"].get("calibration", "auto")).lower()
    use_pw = bool(cfg["training"].get("use_pos_weight", False))
    cal_method = "platt" if (cal_req == "platt" or (cal_req == "auto" and use_pw)) else "temperature"

    if cal_method == "platt":
        temperature, cal_bias = fit_platt_scaling(mean_val_logits, v_labels)
    else:
        temperature = fit_temperature_scaling(mean_val_logits, v_labels)
        cal_bias = 0.0

    val_probs = apply_temperature(mean_val_logits, temperature, bias=cal_bias)
    test_probs = apply_temperature(mean_test_logits, temperature, bias=cal_bias)
    val_optimal_threshold = find_optimal_f1_threshold(val_probs, v_labels)

    val_cal_summary = compute_calibration_summary(v_labels, mean_val_logits, temperature, bias=cal_bias)
    test_cal_summary = compute_calibration_summary(t_labels, mean_test_logits, temperature, bias=cal_bias)
    test_metrics = compute_classification_metrics(
        t_labels, test_probs, threshold=0.5, val_optimal_threshold=val_optimal_threshold
    )
    av_arr = np.asarray([str(x) for x in test_data["av_training_set"]])
    test_class_counts = {
        "N_PC": int(np.sum(av_arr == "PC")),
        "N_AFP": int(np.sum(av_arr == "AFP")),
        "N_NTP": int(np.sum(av_arr == "NTP")),
        "n_total": int(len(t_labels)),
        "n_kepids": int(len(np.unique(test_data["kepid"]))),
    }

    meta = {
        "model_config": cfg["model"],
        "training_config": cfg["training"],
        "checkpoints": ckpt_names,
        "calibration_method": cal_method,
        "temperature": float(temperature),
        "calibration_bias": float(cal_bias),
        "val_optimal_threshold": float(val_optimal_threshold),
        "split_col": split_col,
        "n_params": member_summaries[0]["n_params"],
        "val_pr_auc": float(average_precision_score(v_labels, val_probs)),
        "val_roc_auc": float(roc_auc_score(v_labels, val_probs)),
        "test_pr_auc": float(test_metrics["pr_auc"]),
        "test_roc_auc": float(test_metrics["roc_auc"]),
        "test_f1_at_05": float(test_metrics["f1"]),
        "test_f1_val_tuned": float(test_metrics.get("f1_val_tuned", test_metrics["f1"])),
        "test_ece": float(test_metrics["ece"]),
        "test_brier": float(test_metrics["brier_score"]),
        "val_calibration": val_cal_summary,
        "test_calibration": test_cal_summary,
        "test_class_counts": test_class_counts,
        "members": member_summaries,
    }
    (ckpt_dir / "ensemble_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    np.savez(
        ckpt_dir / "predictions.npz",
        val_logits=mean_val_logits.astype(np.float32),
        val_probs=val_probs.astype(np.float32),
        val_labels=v_labels.astype(np.int64),
        val_optimal_threshold=np.array([val_optimal_threshold], dtype=np.float32),
        test_logits=mean_test_logits.astype(np.float32),
        test_probs=test_probs.astype(np.float32),
        test_labels=t_labels.astype(np.int64),
        test_av_class=test_data["av_training_set"],
        test_kepid=test_data["kepid"],
        test_tce_id=test_data["tce_id"],
        test_snr=test_data.get("tce_model_snr", np.full(len(t_labels), np.nan, dtype=np.float32)),
        test_depth=test_data.get("tce_depth", np.full(len(t_labels), np.nan, dtype=np.float32)),
        test_period=test_data.get("tce_period", np.full(len(t_labels), np.nan, dtype=np.float32)),
    )
    logger.info(
        "Ensemble complete (%s) | cal=%s (T=%.3f, b=%.3f) | thr*=%.3f | "
        "Test PR-AUC=%.4f | ROC-AUC=%.4f | F1@0.5=%.4f | F1@thr*=%.4f | "
        "ECE=%.4f (uncal %.4f) | Brier=%.4f (uncal %.4f) | counts=%s",
        cfg["model"]["name"],
        cal_method,
        temperature,
        cal_bias,
        val_optimal_threshold,
        meta["test_pr_auc"],
        meta["test_roc_auc"],
        meta["test_f1_at_05"],
        meta["test_f1_val_tuned"],
        test_cal_summary["ece_cal"],
        test_cal_summary["ece_uncal"],
        test_cal_summary["brier_cal"],
        test_cal_summary["brier_uncal"],
        test_class_counts,
    )
    return meta


def train_and_eval_member(
    config_path: str | Path,
    h5_path: str | Path,
    member_idx: int,
    split_col: str = "split",
    prefer_gpu: bool = True,
    resume: bool = True,
    checkpoint_dir_override: str | Path | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Train & evaluate one ensemble member and persist its checkpoint + logits for aggregation."""
    cfg = _resolve_training_config(config_path, **overrides)
    device = get_device(prefer_gpu=prefer_gpu)
    use_mv_req = bool(cfg["model"].get("use_multiview", False))
    train_data = load_h5_split(h5_path, "train", split_col=split_col, use_multiview=use_mv_req)
    val_data = load_h5_split(h5_path, "val", split_col=split_col, use_multiview=use_mv_req)
    test_data = load_h5_split(h5_path, "test", split_col=split_col, use_multiview=use_mv_req)

    actual_mv = bool(use_mv_req and train_data.get("has_multiview", False))
    cfg["model"]["use_multiview"] = actual_mv

    ckpt_dir = Path(checkpoint_dir_override or cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_seed = int(cfg["training"].get("seed", 42))
    member_seed = base_seed + int(member_idx) * 101
    ckpt_name = f"member_{int(member_idx):02d}_seed{member_seed}.pt"
    eval_path = ckpt_dir / f"member_{int(member_idx):02d}_seed{member_seed}.eval.npz"

    if resume and (ckpt_dir / ckpt_name).exists() and eval_path.exists():
        ev = np.load(eval_path, allow_pickle=True)
        summary = json.loads(str(ev["summary_json"][0]))
        return {
            "member_idx": int(member_idx),
            "ckpt_name": ckpt_name,
            "val_pr_auc": float(summary["best_val_pr_auc"]),
            "summary": summary,
        }

    model, summary = train_single_member(
        cfg=cfg,
        train_data=train_data,
        val_data=val_data,
        seed=member_seed,
        device=device,
        checkpoint_path=ckpt_dir / ckpt_name,
    )
    val_ds = ExoplanetViewDataset(val_data, is_train=False, use_multiview=actual_mv)
    test_ds = ExoplanetViewDataset(test_data, is_train=False, use_multiview=actual_mv)
    v_logits, _ = predict_loader(model, DataLoader(val_ds, batch_size=64, shuffle=False), device)
    t_logits, _ = predict_loader(model, DataLoader(test_ds, batch_size=64, shuffle=False), device)

    np.savez(
        eval_path,
        val_logits=v_logits.astype(np.float32),
        test_logits=t_logits.astype(np.float32),
        summary_json=np.array([json.dumps(summary)], dtype=object),
    )
    return {
        "member_idx": int(member_idx),
        "ckpt_name": ckpt_name,
        "val_pr_auc": float(summary["best_val_pr_auc"]),
        "summary": summary,
    }


def finalize_ensemble_from_members(
    config_path: str | Path,
    h5_path: str | Path,
    split_col: str = "split",
    checkpoint_dir_override: str | Path | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Load saved per-member eval logits, calibrate on Val, and write ensemble_meta.json + predictions.npz."""
    cfg = _resolve_training_config(config_path, **overrides)
    use_mv_req = bool(cfg["model"].get("use_multiview", False))
    val_data = load_h5_split(h5_path, "val", split_col=split_col, use_multiview=use_mv_req)
    test_data = load_h5_split(h5_path, "test", split_col=split_col, use_multiview=use_mv_req)
    cfg["model"]["use_multiview"] = bool(use_mv_req and val_data.get("has_multiview", False))

    ckpt_dir = Path(checkpoint_dir_override or cfg["training"]["checkpoint_dir"])
    base_seed = int(cfg["training"].get("seed", 42))
    ensemble_size = int(cfg["training"].get("ensemble_size", 5))

    ckpt_names: list[str] = []
    member_summaries: list[dict[str, Any]] = []
    val_logits_list: list[np.ndarray] = []
    test_logits_list: list[np.ndarray] = []
    for m_idx in range(ensemble_size):
        member_seed = base_seed + m_idx * 101
        ckpt_name = f"member_{m_idx:02d}_seed{member_seed}.pt"
        eval_path = ckpt_dir / f"member_{m_idx:02d}_seed{member_seed}.eval.npz"
        ev = np.load(eval_path, allow_pickle=True)
        ckpt_names.append(ckpt_name)
        member_summaries.append(json.loads(str(ev["summary_json"][0])))
        val_logits_list.append(ev["val_logits"].astype(np.float32))
        test_logits_list.append(ev["test_logits"].astype(np.float32))

    return _finalize_ensemble_artifacts(
        cfg=cfg,
        ckpt_dir=ckpt_dir,
        ckpt_names=ckpt_names,
        member_summaries=member_summaries,
        val_logits_list=val_logits_list,
        test_logits_list=test_logits_list,
        val_data=val_data,
        test_data=test_data,
        split_col=split_col,
    )


def train_ensemble(
    config_path: str | Path,
    h5_path: str | Path,
    split_col: str = "split",
    epochs_override: int | None = None,
    ensemble_size_override: int | None = None,
    batch_size_override: int | None = None,
    checkpoint_dir_override: str | Path | None = None,
    lr_override: float | None = None,
    use_pos_weight_override: bool | None = None,
    pos_weight_scale_override: float | None = None,
    min_epochs_override: int | None = None,
    warmup_epochs_override: int | None = None,
    lr_schedule_override: str | None = None,
    calibration_override: str | None = None,
    splits_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Train K independently seeded 1D CNNs, calibrate on Val, and score Test."""
    cfg = _resolve_training_config(
        config_path,
        epochs_override=epochs_override,
        ensemble_size_override=ensemble_size_override,
        batch_size_override=batch_size_override,
        lr_override=lr_override,
        use_pos_weight_override=use_pos_weight_override,
        pos_weight_scale_override=pos_weight_scale_override,
        min_epochs_override=min_epochs_override,
        warmup_epochs_override=warmup_epochs_override,
        lr_schedule_override=lr_schedule_override,
        calibration_override=calibration_override,
    )

    device = get_device(prefer_gpu=True)
    logger.info("Training %s on device=%s (split_col=%s)", cfg["model"]["name"], device, split_col)

    use_mv_req = bool(cfg["model"].get("use_multiview", False))
    if splits_cache is not None:
        train_data = splits_cache["train"]
        val_data = splits_cache["val"]
        test_data = splits_cache["test"]
    else:
        train_data = load_h5_split(h5_path, "train", split_col=split_col, use_multiview=use_mv_req)
        val_data = load_h5_split(h5_path, "val", split_col=split_col, use_multiview=use_mv_req)
        test_data = load_h5_split(h5_path, "test", split_col=split_col, use_multiview=use_mv_req)

    actual_mv = bool(use_mv_req and train_data.get("has_multiview", False))
    cfg["model"]["use_multiview"] = actual_mv

    ckpt_dir = Path(checkpoint_dir_override or cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(cfg["training"].get("seed", 42))
    ensemble_size = int(cfg["training"].get("ensemble_size", 5))
    eval_bs = max(64, int(cfg["training"].get("batch_size", 64)))
    pin_mem = device.type == "cuda"

    val_ds = ExoplanetViewDataset(val_data, is_train=False, use_multiview=actual_mv)
    test_ds = ExoplanetViewDataset(test_data, is_train=False, use_multiview=actual_mv)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, pin_memory=pin_mem)

    val_logits_list: list[np.ndarray] = []
    test_logits_list: list[np.ndarray] = []
    ckpt_names: list[str] = []
    member_summaries: list[dict[str, Any]] = []

    for m_idx in range(ensemble_size):
        member_seed = base_seed + m_idx * 101
        ckpt_name = f"member_{m_idx:02d}_seed{member_seed}.pt"
        model, summary = train_single_member(
            cfg=cfg,
            train_data=train_data,
            val_data=val_data,
            seed=member_seed,
            device=device,
            checkpoint_path=ckpt_dir / ckpt_name,
        )
        v_logits, _ = predict_loader(model, val_loader, device)
        t_logits, _ = predict_loader(model, test_loader, device)
        val_logits_list.append(v_logits)
        test_logits_list.append(t_logits)
        ckpt_names.append(ckpt_name)
        member_summaries.append(summary)
        logger.info(
            "Member %d/%d complete | params=%d | best_epoch=%d | val_PR_AUC=%.4f",
            m_idx + 1,
            ensemble_size,
            summary["n_params"],
            summary["best_epoch"],
            summary["best_val_pr_auc"],
        )

    return _finalize_ensemble_artifacts(
        cfg=cfg,
        ckpt_dir=ckpt_dir,
        ckpt_names=ckpt_names,
        member_summaries=member_summaries,
        val_logits_list=val_logits_list,
        test_logits_list=test_logits_list,
        val_data=val_data,
        test_data=test_data,
        split_col=split_col,
    )


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Train PyTorch 1D CNN Exoplanet Finder ensemble.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--h5-path", required=True)
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--ensemble-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--use-pos-weight", choices=["true", "false"], default=None)
    parser.add_argument("--pos-weight-scale", type=float, default=None)
    parser.add_argument("--min-epochs", type=int, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--lr-schedule", choices=["cosine", "plateau"], default=None)
    parser.add_argument("--calibration", choices=["auto", "temperature", "platt"], default=None)
    args = parser.parse_args()
    pw_override = None if args.use_pos_weight is None else (args.use_pos_weight == "true")
    train_ensemble(
        config_path=args.config,
        h5_path=args.h5_path,
        split_col=args.split_col,
        epochs_override=args.epochs,
        ensemble_size_override=args.ensemble_size,
        batch_size_override=args.batch_size,
        checkpoint_dir_override=args.checkpoint_dir,
        lr_override=args.lr,
        use_pos_weight_override=pw_override,
        pos_weight_scale_override=args.pos_weight_scale,
        min_epochs_override=args.min_epochs,
        warmup_epochs_override=args.warmup_epochs,
        lr_schedule_override=args.lr_schedule,
        calibration_override=args.calibration,
    )


if __name__ == "__main__":
    main()
