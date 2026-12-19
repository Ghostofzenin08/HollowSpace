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

from exoplanet_finder.models.ensemble import ExoplanetEnsemble
from exoplanet_finder.utils import setup_logging

logger = logging.getLogger(__name__)


def export_ensemble_to_onnx(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    opset: int = 17,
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

    onnx_meta = {
        "model_config": meta["model_config"],
        "onnx_files": onnx_files,
        "temperature": float(meta.get("temperature", 1.0)),
        "use_multiview": use_mv,
        "opset": opset,
        "max_parity_diff": max(max_diffs),
        "single_member_latency_ms": round(float(np.mean(latencies_ms)), 3),
    }
    (out_dir / "onnx_meta.json").write_text(json.dumps(onnx_meta, indent=2), encoding="utf-8")
    logger.info(
        "Exported %d ONNX models to %s | max_diff=%.2e | avg_member_ms=%.2f",
        len(onnx_files),
        out_dir,
        onnx_meta["max_parity_diff"],
        onnx_meta["single_member_latency_ms"],
    )
    return onnx_meta


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Export PyTorch ExoplanetEnsemble to ONNX.")
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints/astroresnet")
    parser.add_argument("--output-dir", default="artifacts/onnx/astroresnet")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    summary = export_ensemble_to_onnx(args.checkpoint_dir, args.output_dir, opset=args.opset)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
