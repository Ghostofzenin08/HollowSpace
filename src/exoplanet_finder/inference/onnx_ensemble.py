"""Sub-20ms CPU ONNX Runtime ensemble server for HollowSpace FastAPI backend."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.special import expit


class OnnxExoplanetEnsemble:
    """Fast, PyTorch-free ONNX Runtime ensemble with temperature calibration."""

    def __init__(self, onnx_dir: str | Path) -> None:
        self.onnx_dir = Path(onnx_dir)
        meta_path = self.onnx_dir / "onnx_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"ONNX metadata not found at {meta_path}")
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.bias = float(self.meta.get("calibration_bias", 0.0))
        self.use_multiview = bool(self.meta.get("use_multiview", True))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sessions: list[ort.InferenceSession] = [
            ort.InferenceSession(
                str(self.onnx_dir / fname),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            for fname in self.meta["onnx_files"]
        ]

    def _calibrate(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64) + self.bias
        return expit(z / max(self.temperature, 1e-4)).astype(np.float32)

    def predict_views(
        self,
        global_view: np.ndarray,
        local_view: np.ndarray,
        odd_view: np.ndarray | None = None,
        even_view: np.ndarray | None = None,
        secondary_view: np.ndarray | None = None,
    ) -> dict[str, float]:
        t0 = time.perf_counter()
        g = np.nan_to_num(np.asarray(global_view, dtype=np.float32), nan=0.0)[None, None, :]
        if self.use_multiview:
            odd = odd_view if odd_view is not None else local_view
            even = even_view if even_view is not None else local_view
            sec = secondary_view if secondary_view is not None else np.zeros(len(local_view), dtype=np.float32)
            loc = np.nan_to_num(np.stack([local_view, odd, even], axis=0).astype(np.float32), nan=0.0)[None, :, :]
            s = np.nan_to_num(np.asarray(sec, dtype=np.float32), nan=0.0)[None, None, :]
            feed = {"global_view": g, "local_view": loc, "secondary_view": s}
        else:
            loc = np.nan_to_num(np.asarray(local_view, dtype=np.float32), nan=0.0)[None, None, :]
            feed = {"global_view": g, "local_view": loc}

        member_logits: list[float] = []
        member_probs: list[float] = []
        for sess in self.sessions:
            logit = float(np.asarray(sess.run(["logit"], feed)[0]).reshape(-1)[0])
            member_logits.append(logit)
            member_probs.append(float(self._calibrate(np.array([logit]))[0]))

        mean_logit = float(np.mean(member_logits))
        cal_prob = float(self._calibrate(np.array([mean_logit]))[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "probability": cal_prob,
            "mean_member_prob": float(np.mean(member_probs)),
            "std_member_prob": float(np.std(member_probs)),
            "mean_logit": mean_logit,
            "n_members": len(self.sessions),
            "latency_ms": round(elapsed_ms, 2),
        }

    def compute_saliency(
        self,
        global_view: np.ndarray,
        local_view: np.ndarray,
        odd_view: np.ndarray | None = None,
        even_view: np.ndarray | None = None,
        secondary_view: np.ndarray | None = None,
        n_global_patches: int = 64,
        n_local_patches: int = 40,
    ) -> dict[str, np.ndarray]:
        """Fast, PyTorch-free 1D perturbation saliency via batched ONNX Runtime inference."""
        g_base = np.nan_to_num(np.asarray(global_view, dtype=np.float32), nan=0.0)
        l_base = np.nan_to_num(np.asarray(local_view, dtype=np.float32), nan=0.0)
        n_g, n_l = len(g_base), len(l_base)

        if self.use_multiview:
            odd = np.nan_to_num(np.asarray(odd_view if odd_view is not None else l_base, dtype=np.float32), nan=0.0)
            even = np.nan_to_num(np.asarray(even_view if even_view is not None else l_base, dtype=np.float32), nan=0.0)
            sec = np.nan_to_num(
                np.asarray(secondary_view if secondary_view is not None else np.zeros(n_l, dtype=np.float32), dtype=np.float32),
                nan=0.0,
            )
            loc_stack = np.stack([l_base, odd, even], axis=0)
        else:
            sec = np.zeros(n_l, dtype=np.float32)
            loc_stack = l_base[None, :]

        # Build global perturbation batch [n_global_patches, 1, 2001]
        g_batch = np.repeat(g_base[None, None, :], n_global_patches, axis=0)
        g_edges = np.linspace(0, n_g, n_global_patches + 1, dtype=int)
        for i in range(n_global_patches):
            g_batch[i, 0, g_edges[i] : g_edges[i + 1]] = 0.0

        # Build local perturbation batch [n_local_patches, C, 201]
        l_batch = np.repeat(loc_stack[None, :, :], n_local_patches, axis=0)
        l_edges = np.linspace(0, n_l, n_local_patches + 1, dtype=int)
        for i in range(n_local_patches):
            l_batch[i, :, l_edges[i] : l_edges[i + 1]] = 0.0

        def _mean_logits(g_in: np.ndarray, l_in: np.ndarray, s_in: np.ndarray) -> np.ndarray:
            # Evaluate in mini-batches of 8 across ensemble so peak ONNX RAM stays < 15 MB
            n_items = len(g_in)
            preds: list[np.ndarray] = []
            for start in range(0, n_items, 8):
                end = min(n_items, start + 8)
                feed = (
                    {
                        "global_view": g_in[start:end],
                        "local_view": l_in[start:end],
                        "secondary_view": s_in[start:end],
                    }
                    if self.use_multiview
                    else {"global_view": g_in[start:end], "local_view": l_in[start:end]}
                )
                outs = [np.asarray(sess.run(["logit"], feed)[0]).reshape(-1) for sess in self.sessions]
                preds.append(np.mean(np.stack(outs, axis=0), axis=0))
            return np.concatenate(preds)

        base_logit = float(_mean_logits(g_base[None, None, :], loc_stack[None, :, :], sec[None, None, :])[0])

        g_logits = _mean_logits(
            g_batch,
            np.repeat(loc_stack[None, :, :], n_global_patches, axis=0),
            np.repeat(sec[None, None, :], n_global_patches, axis=0),
        )
        l_logits = _mean_logits(
            np.repeat(g_base[None, None, :], n_local_patches, axis=0),
            l_batch,
            np.repeat(sec[None, None, :], n_local_patches, axis=0),
        )

        g_patch_imp = np.abs(base_logit - g_logits)
        l_patch_imp = np.abs(base_logit - l_logits)

        g_cam = np.zeros(n_g, dtype=np.float32)
        for i in range(n_global_patches):
            g_cam[g_edges[i] : g_edges[i + 1]] = g_patch_imp[i]
        # Smooth patch boundaries slightly for clean heatmap appearance
        g_cam = np.convolve(g_cam, np.ones(25, dtype=np.float32) / 25.0, mode="same")
        if float(np.max(g_cam)) > 1e-8:
            g_cam = g_cam / float(np.max(g_cam))

        l_cam = np.zeros(n_l, dtype=np.float32)
        for i in range(n_local_patches):
            l_cam[l_edges[i] : l_edges[i + 1]] = l_patch_imp[i]
        l_cam = np.convolve(l_cam, np.ones(7, dtype=np.float32) / 7.0, mode="same")
        if float(np.max(l_cam)) > 1e-8:
            l_cam = l_cam / float(np.max(l_cam))

        return {"global_cam": np.clip(g_cam, 0.0, 1.0), "local_cam": np.clip(l_cam, 0.0, 1.0)}
