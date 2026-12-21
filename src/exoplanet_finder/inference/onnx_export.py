"""Export trained PyTorch ExoplanetEnsemble checkpoints to ONNX Runtime with parity checks."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from exoplanet_finder.data.dataset import load_h5_split
from exoplanet_finder.evaluation.metrics import compute_classification_metrics
from exoplanet_finder.models.ensemble import ExoplanetEnsemble, apply_temperature
from exoplanet_finder.utils import setup_logging

logger = logging.getLogger(__name__)


def export_ensemble_to_onnx(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    opset: int = 17,
    h5_path: str | Path | None = None,
    parity_samples: int = 256,
    test_data_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export all members of a PyTorch ensemble to ONNX and verify numerical parity."""
    ckpt_dir = Path(checkpoint_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((ckpt_dir / "ensemble_meta.json").read_text(encoding="utf-8"))
    ensemble = ExoplanetEnsemble.from_checkpoint_dir(ckpt_dir, device="cpu")
    use_mv = bool(ensemble.use_multiview)

    g_dummy = torch.randn(1, 1, 2001, dtype=torch.float32)
    l_dummy = torch.randn(1, 3 if use_mv else 1, 201, dtype=torch.float32)
    s_dummy = torch.randn(1, 1, 201, dtype=torch.float32)

    onnx_files: list[str] = []
    max_diffs: list[float] = []
    latencies_ms: list[float] = []

    for idx, model in enumerate(ensemble.models):
        model.eval()
        fname = f"member_{idx:02d}.onnx"
        onnx_path = out_dir / fname

        if use_mv:
            inputs = (g_dummy, l_dummy, s_dummy)
            input_names = ["global_view", "local_view", "secondary_view"]
            dynamic_axes = {
                "global_view": {0: "batch"},
                "local_view": {0: "batch"},
                "secondary_view": {0: "batch"},
                "logit": {0: "batch"},
            }
        else:
            inputs = (g_dummy, l_dummy)
            input_names = ["global_view", "local_view"]
            dynamic_axes = {
                "global_view": {0: "batch"},
                "local_view": {0: "batch"},
                "logit": {0: "batch"},
            }

        torch.onnx.export(
            model,
            inputs,
            str(onnx_path),
            opset_version=opset,
            input_names=input_names,
            output_names=["logit"],
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

        # Verify numerical parity & benchmark CPU inference speed
        with torch.no_grad():
            pt_out = model(*inputs).numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_inputs = {name: t.numpy() for name, t in zip(input_names, inputs, strict=True)}
        t0 = time.perf_counter()
        ort_out = sess.run(["logit"], ort_inputs)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        diff = float(np.max(np.abs(pt_out - ort_out)))
        if diff > 1e-4:
            raise AssertionError(f"ONNX parity check failed for {fname}: max_diff={diff}")
        onnx_files.append(fname)
        max_diffs.append(diff)
        latencies_ms.append(dt_ms)

    temperature = float(meta.get("temperature", 1.0))
    cal_bias = float(meta.get("calibration_bias", 0.0))

    batch_parity: dict[str, Any] = {}
    if test_data_override is not None or (h5_path is not None and Path(h5_path).exists()):
        test_data = (
            test_data_override
            if test_data_override is not None
            else load_h5_split(h5_path, "test", split_col="split", use_multiview=use_mv)
        )
        n_total = len(test_data["label"])
        n_chk = min(int(parity_samples), n_total) if parity_samples > 0 else n_total
        if n_chk > 0:
            g_arr = np.nan_to_num(test_data["global_view"][:n_chk], nan=0.0)[:, None, :].astype(np.float32)
            if use_mv:
                l_arr = np.nan_to_num(
                    np.stack(
                        [test_data["local_view"][:n_chk], test_data["odd_view"][:n_chk], test_data["even_view"][:n_chk]],
                        axis=1,
                    ),
                    nan=0.0,
                ).astype(np.float32)
                s_arr = np.nan_to_num(test_data["secondary_view"][:n_chk], nan=0.0)[:, None, :].astype(np.float32)
                pt_args: tuple[torch.Tensor, ...] = (
                    torch.from_numpy(g_arr),
                    torch.from_numpy(l_arr),
                    torch.from_numpy(s_arr),
                )
                ort_feed = {"global_view": g_arr, "local_view": l_arr, "secondary_view": s_arr}
            else:
                l_arr = np.nan_to_num(test_data["local_view"][:n_chk], nan=0.0)[:, None, :].astype(np.float32)
                pt_args = (torch.from_numpy(g_arr), torch.from_numpy(l_arr))
                ort_feed = {"global_view": g_arr, "local_view": l_arr}

            pt_member_logits = []
            ort_member_logits = []
            for model, fname in zip(ensemble.models, onnx_files, strict=True):
                with torch.no_grad():
                    pt_member_logits.append(model(*pt_args).numpy())
                sess = ort.InferenceSession(str(out_dir / fname), providers=["CPUExecutionProvider"])
                ort_member_logits.append(np.asarray(sess.run(["logit"], ort_feed)[0]).reshape(-1))

            pt_mean_logits = np.mean(np.stack(pt_member_logits, axis=0), axis=0)
            ort_mean_logits = np.mean(np.stack(ort_member_logits, axis=0), axis=0)
            pt_probs = apply_temperature(pt_mean_logits, temperature, bias=cal_bias)
            ort_probs = apply_temperature(ort_mean_logits, temperature, bias=cal_bias)

            logit_diff = float(np.max(np.abs(pt_mean_logits - ort_mean_logits)))
            prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
            if prob_diff > 1e-4:
                raise AssertionError(f"ONNX batch probability parity failed: max_prob_diff={prob_diff}")
            m = compute_classification_metrics(test_data["label"][:n_chk], ort_probs)
            batch_parity = {
                "n_parity_samples": int(n_chk),
                "batch_max_logit_diff": logit_diff,
                "batch_max_prob_diff": prob_diff,
                "onnx_parity_pr_auc": float(m["pr_auc"]),
                "onnx_parity_ece": float(m["ece"]),
                "onnx_parity_brier": float(m["brier_score"]),
            }

    onnx_meta = {
        "model_config": meta["model_config"],
        "onnx_files": onnx_files,
        "calibration_method": meta.get("calibration_method", "temperature"),
        "temperature": temperature,
        "calibration_bias": cal_bias,
        "use_multiview": use_mv,
        "opset": opset,
        "max_parity_diff": max(max_diffs),
        "single_member_latency_ms": round(float(np.mean(latencies_ms)), 3),
        **batch_parity,
    }
    (out_dir / "onnx_meta.json").write_text(json.dumps(onnx_meta, indent=2), encoding="utf-8")
    logger.info(
        "Exported %d ONNX models to %s | max_diff=%.2e | avg_member_ms=%.2f | batch_parity=%s",
        len(onnx_files),
        out_dir,
        onnx_meta["max_parity_diff"],
        onnx_meta["single_member_latency_ms"],
        batch_parity or "dummy-only",
    )
    return onnx_meta


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Export PyTorch ExoplanetEnsemble to ONNX.")
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints/astroresnet")
    parser.add_argument("--output-dir", default="artifacts/onnx/astroresnet")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--h5-path", default=None)
    parser.add_argument("--parity-samples", type=int, default=256)
    args = parser.parse_args()
    summary = export_ensemble_to_onnx(
        args.checkpoint_dir,
        args.output_dir,
        opset=args.opset,
        h5_path=args.h5_path,
        parity_samples=args.parity_samples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
