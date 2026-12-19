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
        self.use_multiview = bool(self.meta.get("use_multiview", True))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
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
        return expit(np.asarray(logits, dtype=np.float64) / max(self.temperature, 1e-4)).astype(np.float32)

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
