"""1D Grad-CAM interpretability for Global and Local 1D CNN towers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exoplanet_finder.models.ensemble import ExoplanetEnsemble


def _normalize_cam(cam: torch.Tensor, target_len: int) -> np.ndarray:
    """ReLU, upsample to target_len, and normalize into [0, 1]."""
    cam = F.relu(cam)
    cam_up = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0), size=target_len, mode="linear", align_corners=False
    ).squeeze()
    arr = cam_up.detach().cpu().numpy().astype(np.float32)
    max_val = float(np.max(arr))
    if max_val > 1e-8:
        arr = arr / max_val
    else:
        arr = np.zeros(target_len, dtype=np.float32)
    return np.clip(arr, 0.0, 1.0)


def compute_1d_gradcam(
    model: nn.Module,
    global_view: np.ndarray,
    local_view: np.ndarray,
    odd_view: np.ndarray | None = None,
    even_view: np.ndarray | None = None,
    secondary_view: np.ndarray | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, np.ndarray]:
    """Compute 1D Grad-CAM saliency profiles aligned to global (2001) and local (201) bins."""
    dev = torch.device(device)
    model = model.to(dev).eval()

    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def _make_fwd_hook(name: str):
        def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            activations[name] = out.detach()
            if out.requires_grad:
                out.register_hook(lambda grad: gradients.__setitem__(name, grad.detach()))

        return _hook

    handles = [
        model.global_last_conv.register_forward_hook(_make_fwd_hook("global")),
        model.local_last_conv.register_forward_hook(_make_fwd_hook("local")),
    ]

    try:
        g_t = torch.from_numpy(np.asarray(global_view, dtype=np.float32)[None, None, :]).to(dev)
        use_mv = bool(getattr(model, "use_multiview", False))
        if use_mv and odd_view is not None and even_view is not None:
            l_arr = np.stack([local_view, odd_view, even_view], axis=0).astype(np.float32)[None, :, :]
            s_arr = (
                np.asarray(secondary_view, dtype=np.float32)[None, None, :]
                if secondary_view is not None
                else np.zeros((1, 1, len(local_view)), dtype=np.float32)
            )
            l_t = torch.from_numpy(l_arr).to(dev)
            s_t: torch.Tensor | None = torch.from_numpy(s_arr).to(dev)
        else:
            l_t = torch.from_numpy(np.asarray(local_view, dtype=np.float32)[None, None, :]).to(dev)
            s_t = None

        model.zero_grad(set_to_none=True)
        logit = model(g_t, l_t, s_t)
        # Backpropagate magnitude so saliency explains both strong planet and strong FP signals
        target = logit.sum() if float(logit.item()) >= 0.0 else (-logit).sum()
        target.backward()

        out: dict[str, np.ndarray] = {}
        for key, target_len in [("global", len(global_view)), ("local", len(local_view))]:
            act = activations[key][0]  # [C, L]
            grad = gradients[key][0]  # [C, L]
            weights = grad.mean(dim=-1, keepdim=True)  # [C, 1]
            cam = (weights * act).sum(dim=0)  # [L]
            out[f"{key}_cam"] = _normalize_cam(cam, target_len=target_len)
        return out
    finally:
        for h in handles:
            h.remove()


def compute_ensemble_gradcam(
    ensemble: ExoplanetEnsemble,
    global_view: np.ndarray,
    local_view: np.ndarray,
    odd_view: np.ndarray | None = None,
    even_view: np.ndarray | None = None,
    secondary_view: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Average 1D Grad-CAM saliency profiles across all ensemble members."""
    g_cams: list[np.ndarray] = []
    l_cams: list[np.ndarray] = []
    for m in ensemble.models:
        cams = compute_1d_gradcam(
            m,
            global_view=global_view,
            local_view=local_view,
            odd_view=odd_view,
            even_view=even_view,
            secondary_view=secondary_view,
            device=ensemble.device,
        )
        g_cams.append(cams["global_cam"])
        l_cams.append(cams["local_cam"])

    mean_g = np.mean(np.stack(g_cams, axis=0), axis=0)
    mean_l = np.mean(np.stack(l_cams, axis=0), axis=0)
    if np.max(mean_g) > 1e-8:
        mean_g = mean_g / np.max(mean_g)
    if np.max(mean_l) > 1e-8:
        mean_l = mean_l / np.max(mean_l)
    return {"global_cam": mean_g.astype(np.float32), "local_cam": mean_l.astype(np.float32)}
