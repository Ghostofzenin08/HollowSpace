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
from exoplanet_finder.models.ensemble import (
    apply_temperature,
    build_model,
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


def train_single_member(
    cfg: dict[str, Any],
    train_data: dict[str, Any],
    val_data: dict[str, Any],
    seed: int,
    device: torch.device,
    checkpoint_path: Path,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train one seeded 1D CNN member with CosineAnnealingLR and Val PR-AUC early stopping."""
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

    batch_size = min(int(tr_cfg.get("batch_size", 64)), max(4, len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    pos_weight = None
    if bool(tr_cfg.get("use_pos_weight", False)):
        pos_rate = float(np.mean(train_data["label"]))
        pos_weight = (1.0 - pos_rate) / max(pos_rate, 1e-4)
    criterion = build_loss(tr_cfg.get("loss", "bce"), pos_weight=pos_weight).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(tr_cfg.get("weight_decay", 0.0)),
    )
    epochs = int(tr_cfg.get("epochs", 40))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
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
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(g, loc, sec)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        val_logits, val_labels = predict_loader(model, val_loader, device)
        val_probs = apply_temperature(val_logits, 1.0)
        val_ap = float(average_precision_score(val_labels, val_probs)) if len(np.unique(val_labels)) > 1 else 0.0
        val_auc = float(roc_auc_score(val_labels, val_probs)) if len(np.unique(val_labels)) > 1 else 0.5

        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_pr_auc": val_ap, "val_roc_auc": val_auc}
        )

        if val_ap > best_val_ap + 1e-5:
            best_val_ap = val_ap
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                logger.info("Seed %d early stopped at epoch %d (best Val PR-AUC=%.4f)", seed, epoch, best_val_ap)
                break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return model, {
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_ap,
        "history": history,
    }


def train_ensemble(
    config_path: str | Path,
    h5_path: str | Path,
    split_col: str = "split",
    epochs_override: int | None = None,
    ensemble_size_override: int | None = None,
    checkpoint_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    """Train K independently seeded 1D CNNs, calibrate temperature on Val, and score Test."""
    cfg = load_yaml(config_path)
    if epochs_override is not None:
        cfg["training"]["epochs"] = int(epochs_override)
    if ensemble_size_override is not None:
        cfg["training"]["ensemble_size"] = int(ensemble_size_override)

    device = get_device(prefer_gpu=True)
    logger.info("Training %s on device=%s (split_col=%s)", cfg["model"]["name"], device, split_col)

    use_mv_req = bool(cfg["model"].get("use_multiview", False))
    train_data = load_h5_split(h5_path, "train", split_col=split_col, use_multiview=use_mv_req)
    val_data = load_h5_split(h5_path, "val", split_col=split_col, use_multiview=use_mv_req)
    test_data = load_h5_split(h5_path, "test", split_col=split_col, use_multiview=use_mv_req)

    actual_mv = bool(use_mv_req and train_data.get("has_multiview", False))
    cfg["model"]["use_multiview"] = actual_mv

    ckpt_dir = Path(checkpoint_dir_override or cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(cfg["training"].get("seed", 42))
    ensemble_size = int(cfg["training"].get("ensemble_size", 5))

    val_ds = ExoplanetViewDataset(val_data, is_train=False, use_multiview=actual_mv)
    test_ds = ExoplanetViewDataset(test_data, is_train=False, use_multiview=actual_mv)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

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
        v_logits, v_labels = predict_loader(model, val_loader, device)
        t_logits, t_labels = predict_loader(model, test_loader, device)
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

    mean_val_logits = np.mean(np.stack(val_logits_list, axis=0), axis=0)
    mean_test_logits = np.mean(np.stack(test_logits_list, axis=0), axis=0)

    # Fit post-hoc temperature scaling strictly on validation logits
    temperature = fit_temperature_scaling(mean_val_logits, v_labels)
    val_probs = apply_temperature(mean_val_logits, temperature)
    test_probs = apply_temperature(mean_test_logits, temperature)

    meta = {
        "model_config": cfg["model"],
        "checkpoints": ckpt_names,
        "temperature": temperature,
        "split_col": split_col,
        "n_params": member_summaries[0]["n_params"],
        "val_pr_auc": float(average_precision_score(v_labels, val_probs)),
        "val_roc_auc": float(roc_auc_score(v_labels, val_probs)),
        "test_pr_auc": float(average_precision_score(t_labels, test_probs)),
        "test_roc_auc": float(roc_auc_score(t_labels, test_probs)),
        "members": member_summaries,
    }
    (ckpt_dir / "ensemble_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    np.savez(
        ckpt_dir / "predictions.npz",
        val_logits=mean_val_logits.astype(np.float32),
        val_probs=val_probs.astype(np.float32),
        val_labels=v_labels.astype(np.int64),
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
        "Ensemble complete (%s) | T=%.3f | Val PR-AUC=%.4f | Test PR-AUC=%.4f | Test ROC-AUC=%.4f",
        cfg["model"]["name"],
        temperature,
        meta["val_pr_auc"],
        meta["test_pr_auc"],
        meta["test_roc_auc"],
    )
    return meta


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Train PyTorch 1D CNN Exoplanet Finder ensemble.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--h5-path", required=True)
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--ensemble-size", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    args = parser.parse_args()
    train_ensemble(
        config_path=args.config,
        h5_path=args.h5_path,
        split_col=args.split_col,
        epochs_override=args.epochs,
        ensemble_size_override=args.ensemble_size,
        checkpoint_dir_override=args.checkpoint_dir,
    )


if __name__ == "__main__":
    main()
