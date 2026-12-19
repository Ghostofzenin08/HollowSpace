"""HollowSpace v2 Production FastAPI Server (ONNX Runtime + SSE + Blind Search + Diagnostics)."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from typing import Any

import h5py
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from backend.cache import PhotometryCache
from backend.schemas import (
    AnalyzeStarRequest,
    PdfReportRequest,
    PixelDiagnosticRequest,
    RefoldRequest,
)
from exoplanet_finder.data.diagnostics import (
    build_traffic_light_scorecard,
    extract_diagnostic_channels,
)
from exoplanet_finder.data.mission_loader import (
    LightCurvePayload,
    load_mission_light_curve,
    parse_uploaded_light_curve,
)
from exoplanet_finder.data.preprocessing import LightCurveViews, generate_views
from exoplanet_finder.evaluation.pixel_diagnostics import compute_tpf_difference_image
from exoplanet_finder.evaluation.report_pdf import generate_vetting_dossier_pdf
from exoplanet_finder.inference.onnx_ensemble import OnnxExoplanetEnsemble
from exoplanet_finder.search.blind_search import (
    blind_detrend,
    candidate_to_dict,
    lock_single_period_ephemeris,
    run_blind_transit_search,
)
from exoplanet_finder.utils import get_project_root, load_yaml

logger = logging.getLogger("hollowspace.api")

ROOT = get_project_root()
DATA_CFG = load_yaml(ROOT / "configs/data.yaml")
CACHE = PhotometryCache(ROOT / "data/cache/api_photometry_cache.sqlite")
_DETREND_MEMO: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_or_compute_detrended(
    cache_key: str,
    payload: LightCurvePayload,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cached = _DETREND_MEMO.get(cache_key)
    if cached is not None:
        return cached
    t_det, f_det, trend = blind_detrend(payload.time, payload.flux)
    if len(_DETREND_MEMO) >= 16:
        _DETREND_MEMO.pop(next(iter(_DETREND_MEMO)))
    _DETREND_MEMO[cache_key] = (t_det, f_det, trend)
    return t_det, f_det, trend

app = FastAPI(
    title="HollowSpace v2 API",
    description="Mission-agnostic Exoplanet Transit Discovery & Multi-Modal ML Vetting API (Kepler / TESS / CSV / FITS).",
    version="2.0.0",
)

cors_origins = os.environ.get("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _InferenceState:
    onnx_ensemble: OnnxExoplanetEnsemble | None = None
    torch_ensemble: Any = None
    engine_name: str = "unloaded"


STATE = _InferenceState()


def _get_onnx_or_torch() -> tuple[Any, str]:
    """Prefer sub-20ms ONNX Runtime (zero PyTorch memory); fall back to PyTorch only if needed."""
    if STATE.onnx_ensemble is not None:
        return STATE.onnx_ensemble, "onnxruntime"
    onnx_dir = ROOT / "artifacts/onnx/astroresnet"
    if (onnx_dir / "onnx_meta.json").exists():
        STATE.onnx_ensemble = OnnxExoplanetEnsemble(onnx_dir)
        STATE.engine_name = "onnxruntime"
        return STATE.onnx_ensemble, "onnxruntime"

    pt = _get_torch_ensemble()
    STATE.engine_name = "pytorch"
    return pt, "pytorch"


def _get_torch_ensemble() -> Any:
    """Lazy-load PyTorch ensemble only when ONNX models are unavailable."""
    if STATE.torch_ensemble is None:
        from exoplanet_finder.models.ensemble import ExoplanetEnsemble

        ckpt_dir = ROOT / "artifacts/checkpoints/astroresnet"
        if not (ckpt_dir / "ensemble_meta.json").exists():
            raise HTTPException(status_code=503, detail="No trained AstroResNet checkpoints available.")
        STATE.torch_ensemble = ExoplanetEnsemble.from_checkpoint_dir(ckpt_dir, device="cpu")
    return STATE.torch_ensemble


def _compute_saliency(
    engine: Any,
    engine_label: str,
    views: LightCurveViews,
) -> dict[str, np.ndarray]:
    if engine_label == "onnxruntime":
        return engine.compute_saliency(
            views.global_view,
            views.local_view,
            views.odd_view,
            views.even_view,
            views.secondary_view,
        )
    from exoplanet_finder.evaluation.gradcam import compute_ensemble_gradcam

    return compute_ensemble_gradcam(
        engine,
        views.global_view,
        views.local_view,
        views.odd_view,
        views.even_view,
        views.secondary_view,
    )


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 3500) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return np.round(x, 5).tolist(), np.round(y, 6).tolist()
    idx = np.linspace(0, len(x) - 1, max_points, dtype=np.int64)
    return np.round(x[idx], 5).tolist(), np.round(y[idx], 6).tolist()


def _estimate_transit_metrics(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration_hours: float,
    candidates: list[dict[str, Any]] | None = None,
) -> tuple[float | None, float | None]:
    """Return (depth_ppm, snr) from matched search candidate or phase-folded detrended flux."""
    if candidates:
        matched = min(candidates, key=lambda c: abs(float(c.get("period", 0.0)) - period))
        if abs(float(matched.get("period", 0.0)) - period) / max(period, 1e-6) < 0.02:
            d = matched.get("depth_ppm")
            s = matched.get("snr")
            if d is not None and s is not None:
                return round(float(d), 1), round(float(s), 2)

    if len(time) < 20 or period <= 0.05:
        return None, None

    half_p = 0.5 * period
    dur_days = max(1e-4, float(duration_hours) / 24.0)
    phase_days = ((time - t0 + half_p) % period) - half_p
    in_mask = np.abs(phase_days) <= 0.5 * dur_days
    oot_mask = np.abs(phase_days) >= 0.75 * dur_days
    if not in_mask.any() or int(oot_mask.sum()) < 10:
        return None, None

    oot_flux = flux[oot_mask]
    in_flux = flux[in_mask]
    oot_med = float(np.median(oot_flux))
    in_med = float(np.median(in_flux))
    depth = max(0.0, oot_med - in_med)
    oot_mad = 1.4826 * float(np.median(np.abs(oot_flux - oot_med)))
    oot_sigma = oot_mad if oot_mad > 1e-8 else float(np.std(oot_flux))
    depth_ppm = round(depth * 1e6, 1)
    snr = round(float(depth / max(oot_sigma, 1e-8) * np.sqrt(float(in_mask.sum()))), 2)
    return depth_ppm, snr


def _run_full_analysis_bundle(
    payload: LightCurvePayload,
    cache_key: str,
    period: float,
    t0: float,
    duration_hours: float,
    detrended_time: np.ndarray | None = None,
    detrended_flux: np.ndarray | None = None,
    trend_flux: np.ndarray | None = None,
    candidates: list[dict[str, Any]] | None = None,
    period_grid: np.ndarray | None = None,
    power_grid: np.ndarray | None = None,
    search_method: str = "manual",
) -> dict[str, Any]:
    """Run 5-view + 4-diagnostic extraction, ONNX inference, 1D Grad-CAM, and Scorecard."""
    if detrended_time is not None and detrended_flux is not None:
        views = generate_views(
            time=detrended_time,
            flux=detrended_flux,
            period=period,
            t0=t0,
            duration_hours=duration_hours,
            detrend=False,
            return_detrended=False,
        )
        t_det = detrended_time
        f_det = detrended_flux
    else:
        views = generate_views(
            time=payload.time,
            flux=payload.flux,
            period=period,
            t0=t0,
            duration_hours=duration_hours,
            detrend=True,
            return_detrended=True,
        )
        t_det = views.detrended_time if views.detrended_time is not None else payload.time
        f_det = views.detrended_flux if views.detrended_flux is not None else payload.flux

    if trend_flux is None:
        trend_flux = views.detrended_trend
    if trend_flux is None:
        _, _, trend_flux = blind_detrend(payload.time, payload.flux)
    if cache_key and cache_key not in _DETREND_MEMO:
        if len(_DETREND_MEMO) >= 16:
            _DETREND_MEMO.pop(next(iter(_DETREND_MEMO)))
        _DETREND_MEMO[cache_key] = (t_det, f_det, trend_flux)

    diag = extract_diagnostic_channels(
        time=t_det,
        detrended_flux=f_det,
        trend_flux=trend_flux,
        period=period,
        t0=t0,
        duration_hours=duration_hours,
        centroid_x=payload.centroid_x,
        centroid_y=payload.centroid_y,
        centroid_time=payload.time,
    )

    engine, engine_label = _get_onnx_or_torch()
    pred = engine.predict_views(
        views.global_view,
        views.local_view,
        views.odd_view,
        views.even_view,
        views.secondary_view,
    )
    pred["engine"] = engine_label

    cams = _compute_saliency(engine, engine_label, views)
    scorecard = build_traffic_light_scorecard(
        views, diag, period=period, duration_hours=duration_hours
    )

    raw_t, raw_f = _downsample_xy(payload.time, payload.flux, max_points=3000)
    det_t, det_f = _downsample_xy(t_det, f_det, max_points=3000)
    depth_ppm, est_snr = _estimate_transit_metrics(
        t_det, f_det, period=period, t0=t0, duration_hours=duration_hours, candidates=candidates
    )
    ephemeris: dict[str, float] = {
        "period": round(float(period), 6),
        "t0": round(float(t0), 6),
        "duration_hours": round(float(duration_hours), 4),
    }
    if depth_ppm is not None and np.isfinite(depth_ppm):
        ephemeris["depth_ppm"] = float(depth_ppm)
    if est_snr is not None and np.isfinite(est_snr):
        ephemeris["snr"] = float(est_snr)

    return {
        "cache_key": cache_key,
        "target_id": payload.target_id,
        "mission": payload.mission,
        "n_points": int(len(payload.time)),
        "n_segments": int(payload.n_segments),
        "cadence_minutes": float(payload.cadence_minutes),
        "metadata": payload.metadata,
        "search_method": search_method,
        "ephemeris": ephemeris,
        "candidates": candidates or [],
        "periodogram": {
            "periods": np.round(period_grid, 5).tolist() if period_grid is not None and len(period_grid) else [],
            "powers": np.round(power_grid, 4).tolist() if power_grid is not None and len(power_grid) else [],
        },
        "timeline": {
            "raw_time": raw_t,
            "raw_flux": raw_f,
            "detrended_time": det_t,
            "detrended_flux": det_f,
        },
        "views": {
            "global_view": np.round(views.global_view, 5).tolist(),
            "local_view": np.round(views.local_view, 5).tolist(),
            "odd_view": np.round(views.odd_view, 5).tolist(),
            "even_view": np.round(views.even_view, 5).tolist(),
            "secondary_view": np.round(views.secondary_view, 5).tolist(),
        },
        "diagnostics": {
            "flux_trend": np.round(diag.flux_trend, 4).tolist(),
            "periodogram_view": np.round(diag.periodogram_view, 4).tolist(),
            "centroid_x": np.round(diag.centroid_view[0], 4).tolist(),
            "centroid_y": np.round(diag.centroid_view[1], 4).tolist(),
            "has_centroids": diag.has_centroids,
            "num_unfolded_transits": diag.num_unfolded_transits,
        },
        "gradcam": {
            "global_cam": np.round(cams["global_cam"], 4).tolist(),
            "local_cam": np.round(cams["local_cam"], 4).tolist(),
        },
        "prediction": pred,
        "scorecard": scorecard,
    }


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    engine, label = _get_onnx_or_torch()
    return {
        "status": "ok",
        "version": "2.0.0",
        "inference_engine": label,
        "n_ensemble_members": len(engine.sessions) if label == "onnxruntime" else len(engine.models),
        "temperature": round(float(engine.temperature), 4),
    }


@app.get("/api/v1/presets")
def list_presets() -> dict[str, Any]:
    return {
        "presets": [
            {
                "id": "kepler_90i",
                "name": "Kepler-90i",
                "target": "KIC 11442793",
                "mission": "kepler",
                "mode": "manual",
                "period": 14.44912,
                "t0": 2.2,
                "duration_hours": 2.70408,
                "badge": "Planet",
                "description": "Low-SNR super-Earth transit in Kepler-90.",
            },
            {
                "id": "kepler_10b",
                "name": "Kepler-10b",
                "target": "KIC 11904151",
                "mission": "kepler",
                "mode": "blind",
                "period": 0.837495,
                "t0": 131.574858,
                "duration_hours": 1.811,
                "badge": "Planet",
                "description": "Rocky ultra-short-period planet; blind search.",
            },
            {
                "id": "eb_2973509",
                "name": "KIC 2973509",
                "target": "KIC 2973509",
                "mission": "kepler",
                "mode": "manual",
                "period": 6.62761,
                "t0": 132.547,
                "duration_hours": 6.13,
                "badge": "Binary",
                "description": "Eccentric eclipsing binary with secondary eclipse.",
            },
            {
                "id": "toi_700",
                "name": "TOI-700",
                "target": "TIC 150428135",
                "mission": "tess",
                "mode": "blind",
                "period": 16.0511,
                "t0": 1325.32,
                "duration_hours": 3.4,
                "badge": "TESS",
                "description": "TESS 2-min SPOC multi-planet target.",
            },
        ]
    }


@app.get("/api/v1/catalog/test")
def list_test_catalog(
    av_class: str | None = Query(default=None, pattern="^(PC|AFP|NTP)$"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    h5_path = ROOT / DATA_CFG["paths"]["multiview_h5"]
    if not h5_path.exists():
        raise HTTPException(status_code=404, detail="Processed multiview_dr24.h5 not found.")

    rows = []
    with h5py.File(h5_path, "r") as hf:
        splits = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in hf["split"][:]]
        for i, sp in enumerate(splits):
            if sp != "test":
                continue
            cls = (
                hf["av_training_set"][i].decode("utf-8")
                if isinstance(hf["av_training_set"][i], bytes)
                else str(hf["av_training_set"][i])
            )
            if av_class is not None and cls != av_class:
                continue
            rows.append(
                {
                    "h5_idx": i,
                    "tce_id": hf["tce_id"][i].decode("utf-8")
                    if isinstance(hf["tce_id"][i], bytes)
                    else str(hf["tce_id"][i]),
                    "kepid": int(hf["kepid"][i]),
                    "av_training_set": cls,
                    "label": int(hf["label"][i]),
                    "period": round(float(hf["tce_period"][i]), 5) if "tce_period" in hf else None,
                    "duration_hours": round(float(hf["tce_duration"][i]), 3) if "tce_duration" in hf else None,
                    "snr": round(float(hf["tce_model_snr"][i]), 2) if "tce_model_snr" in hf else None,
                }
            )
    return {"total": len(rows), "items": rows[offset : offset + limit]}


@app.get("/api/v1/catalog/test/{h5_idx}")
def inspect_test_tce(h5_idx: int) -> dict[str, Any]:
    h5_path = ROOT / DATA_CFG["paths"]["multiview_h5"]
    if not h5_path.exists():
        raise HTTPException(status_code=404, detail="Processed multiview_dr24.h5 not found.")

    with h5py.File(h5_path, "r") as hf:
        if h5_idx < 0 or h5_idx >= len(hf["tce_id"]):
            raise HTTPException(status_code=404, detail="Invalid h5_idx.")
        has_mv = "odd_view" in hf
        views = LightCurveViews(
            global_view=hf["global_view"][h5_idx].astype(np.float32),
            local_view=hf["local_view"][h5_idx].astype(np.float32),
            odd_view=hf["odd_view"][h5_idx].astype(np.float32) if has_mv else hf["local_view"][h5_idx].astype(np.float32),
            even_view=hf["even_view"][h5_idx].astype(np.float32) if has_mv else hf["local_view"][h5_idx].astype(np.float32),
            secondary_view=hf["secondary_view"][h5_idx].astype(np.float32) if has_mv else np.zeros(201, dtype=np.float32),
        )
        tce_id = (
            hf["tce_id"][h5_idx].decode("utf-8")
            if isinstance(hf["tce_id"][h5_idx], bytes)
            else str(hf["tce_id"][h5_idx])
        )
        kepid = int(hf["kepid"][h5_idx])
        av_cls = (
            hf["av_training_set"][h5_idx].decode("utf-8")
            if isinstance(hf["av_training_set"][h5_idx], bytes)
            else str(hf["av_training_set"][h5_idx])
        )
        period = float(hf["tce_period"][h5_idx]) if "tce_period" in hf else 0.0
        duration_h = float(hf["tce_duration"][h5_idx]) if "tce_duration" in hf else 0.0
        snr = float(hf["tce_model_snr"][h5_idx]) if "tce_model_snr" in hf else 0.0
        depth_ppm = float(hf["tce_depth"][h5_idx]) if "tce_depth" in hf else None

    engine, engine_label = _get_onnx_or_torch()
    pred = engine.predict_views(
        views.global_view, views.local_view, views.odd_view, views.even_view, views.secondary_view
    )
    pred["engine"] = engine_label

    cams = _compute_saliency(engine, engine_label, views)
    scorecard = build_traffic_light_scorecard(
        views, diag=None, period=period, duration_hours=duration_h
    )

    ephemeris: dict[str, float] = {
        "period": round(period, 5),
        "t0": 0.0,
        "duration_hours": round(duration_h, 3),
        "snr": round(snr, 2),
    }
    if depth_ppm is not None and np.isfinite(depth_ppm) and depth_ppm >= 0.0:
        ephemeris["depth_ppm"] = round(depth_ppm, 1)

    return {
        "h5_idx": h5_idx,
        "tce_id": tce_id,
        "target_id": f"KIC {kepid}",
        "kepid": kepid,
        "mission": "kepler",
        "av_training_set": av_cls,
        "ephemeris": ephemeris,
        "views": {
            "global_view": np.round(views.global_view, 5).tolist(),
            "local_view": np.round(views.local_view, 5).tolist(),
            "odd_view": np.round(views.odd_view, 5).tolist(),
            "even_view": np.round(views.even_view, 5).tolist(),
            "secondary_view": np.round(views.secondary_view, 5).tolist(),
        },
        "gradcam": {
            "global_cam": np.round(cams["global_cam"], 4).tolist(),
            "local_cam": np.round(cams["local_cam"], 4).tolist(),
        },
        "prediction": pred,
        "scorecard": scorecard,
    }


@app.get("/api/v1/catalog/unk-leaderboard")
def list_unk_candidates(
    min_snr: float = Query(default=10.0, ge=0.0),
    max_period: float = Query(default=40.0, ge=0.5),
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    """Browse NASA DR24's 4,630 unlabeled (UNK) TCEs for citizen-science live vetting."""
    unk_path = ROOT / DATA_CFG["paths"]["unk_candidates"]
    if not unk_path.exists():
        raise HTTPException(status_code=404, detail="Unlabeled DR24 UNK table not found.")
    df = pd.read_parquet(unk_path)
    sub = df.loc[
        (df["tce_model_snr"] >= min_snr)
        & (df["tce_period"] <= max_period)
        & (df["tce_depth"] > 0)
    ].sort_values("tce_model_snr", ascending=False)
    items = []
    for r in sub.head(limit).itertuples(index=False):
        items.append(
            {
                "tce_id": str(r.tce_id),
                "kepid": int(r.kepid),
                "period": round(float(r.tce_period), 5),
                "t0": round(float(r.tce_time0bk), 4),
                "duration_hours": round(float(r.tce_duration), 3),
                "depth_ppm": round(float(r.tce_depth), 1),
                "snr": round(float(r.tce_model_snr), 2),
            }
        )
    return {"total_unk_catalog": int(len(df)), "filtered_count": int(len(sub)), "items": items}


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/v1/analyze/star/stream")
def analyze_star_stream(req: AnalyzeStarRequest) -> StreamingResponse:
    """Stream real-time astrophysical pipeline progress via Server-Sent Events (SSE)."""

    def event_generator() -> Iterator[str]:
        try:
            cache_key = f"{req.mission}:{req.target.strip().lower()}:{req.max_segments}"
            yield _sse_event(
                "progress",
                {"step": "fetching", "pct": 15, "message": f"Fetching {req.target}..."},
            )
            payload = CACHE.get(cache_key)
            if payload is None:
                payload = load_mission_light_curve(
                    target=req.target,
                    mission=req.mission,
                    max_segments=req.max_segments,
                    cache_dir=ROOT / DATA_CFG["paths"]["fits_cache"],
                )
                CACHE.put(cache_key, payload)
                cache_note = "live from NASA archive"
            else:
                cache_note = "instant cache hit"

            yield _sse_event(
                "progress",
                {
                    "step": "detrending",
                    "pct": 40,
                    "message": f"Detrending {len(payload.time):,} cadences ({cache_note})...",
                },
            )

            candidates_dicts: list[dict[str, Any]] = []
            period_grid = None
            power_grid = None
            det_t = None
            det_f = None
            trend_f = None
            used_method = "manual"

            if req.mode == "blind" or req.period is None or req.t0 is None or req.duration_hours is None:
                yield _sse_event(
                    "progress",
                    {
                        "step": "blind_search",
                        "pct": 60,
                        "message": f"Running {req.search_method.upper()} transit search...",
                    },
                )
                search_res = run_blind_transit_search(
                    payload.time,
                    payload.flux,
                    method=req.search_method,
                    max_planets=3,
                )
                if not search_res.candidates:
                    raise ValueError("No periodic transit signals detected above noise floor.")
                candidates_dicts = [candidate_to_dict(c) for c in search_res.candidates]
                top = search_res.candidates[0]
                period = top.period
                t0 = top.t0
                duration_h = top.duration_hours
                period_grid = search_res.period_grid
                power_grid = search_res.power_grid
                det_t = search_res.detrended_time
                det_f = search_res.detrended_flux
                trend_f = search_res.trend_flux
                used_method = search_res.method
            else:
                period = float(req.period)
                t0 = float(req.t0)
                duration_h = float(req.duration_hours)

            yield _sse_event(
                "progress",
                {
                    "step": "inference",
                    "pct": 85,
                    "message": f"Scoring P={period:.4f} d...",
                },
            )
            bundle = _run_full_analysis_bundle(
                payload=payload,
                cache_key=cache_key,
                period=period,
                t0=t0,
                duration_hours=duration_h,
                detrended_time=det_t,
                detrended_flux=det_f,
                trend_flux=trend_f,
                candidates=candidates_dicts,
                period_grid=period_grid,
                power_grid=power_grid,
                search_method=used_method,
            )
            yield _sse_event("complete", bundle)
        except Exception as exc:
            logger.exception("Error analyzing target %s", req.target)
            yield _sse_event("error", {"detail": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/v1/analyze/fold")
def refold_cached_star(req: RefoldRequest) -> dict[str, Any]:
    """Instant interactive re-folding & re-scoring when user clicks a periodogram peak or drags sliders."""
    payload = CACHE.get(req.cache_key)
    if payload is None:
        raise HTTPException(status_code=404, detail="Cached light curve expired; re-run star analysis first.")
    period, t0, duration_hours = req.period, req.t0, req.duration_hours
    t_det, f_det, trend_flux = _get_or_compute_detrended(req.cache_key, payload)
    if req.optimize_t0:
        period, t0, duration_hours = lock_single_period_ephemeris(
            t_det, f_det, req.period, req.t0, req.duration_hours, already_detrended=True
        )
    return _run_full_analysis_bundle(
        payload=payload,
        cache_key=req.cache_key,
        period=period,
        t0=t0,
        duration_hours=duration_hours,
        detrended_time=t_det,
        detrended_flux=f_det,
        trend_flux=trend_flux,
        search_method="interactive_refold",
    )


@app.post("/api/v1/analyze/upload")
async def analyze_uploaded_file(
    file: UploadFile = File(...),  # noqa: B008
    mode: str = Form("blind"),
    period: float | None = Form(None),
    t0: float | None = Form(None),
    duration_hours: float | None = Form(None),
) -> dict[str, Any]:
    """Accept drag-and-drop CSV, TSV, or FITS light curves."""
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 25 MB limit.")
    try:
        payload = parse_uploaded_light_curve(content, file.filename or "uploaded.csv")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse light curve: {exc}") from exc

    cache_key = f"upload:{payload.target_id}:{len(content)}"
    CACHE.put(cache_key, payload)

    if mode == "blind" or period is None or t0 is None or duration_hours is None:
        search_res = run_blind_transit_search(payload.time, payload.flux, method="bls", max_planets=3)
        if not search_res.candidates:
            raise HTTPException(status_code=422, detail="No periodic transit candidates detected.")
        top = search_res.candidates[0]
        return _run_full_analysis_bundle(
            payload=payload,
            cache_key=cache_key,
            period=top.period,
            t0=top.t0,
            duration_hours=top.duration_hours,
            detrended_time=search_res.detrended_time,
            detrended_flux=search_res.detrended_flux,
            trend_flux=search_res.trend_flux,
            candidates=[candidate_to_dict(c) for c in search_res.candidates],
            period_grid=search_res.period_grid,
            power_grid=search_res.power_grid,
            search_method="bls",
        )

    return _run_full_analysis_bundle(
        payload=payload,
        cache_key=cache_key,
        period=float(period),
        t0=float(t0),
        duration_hours=float(duration_hours),
        search_method="manual",
    )


@app.post("/api/v1/diagnostics/pixel")
def pixel_difference_diagnostic(req: PixelDiagnosticRequest) -> dict[str, Any]:
    """Compute LATTE-style Target Pixel File In-Transit vs Out-of-Transit difference heatmap."""
    try:
        return compute_tpf_difference_image(
            target=req.target,
            mission=req.mission,
            period=req.period,
            t0=req.t0,
            duration_hours=req.duration_hours,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/report/pdf")
def export_pdf_dossier(req: PdfReportRequest) -> Response:
    """Return a downloadable 1-page vector PDF Exoplanet Vetting Dossier."""
    pdf_bytes = generate_vetting_dossier_pdf(
        target_id=req.target_id,
        mission=req.mission,
        ephemeris=req.ephemeris,
        prediction=req.prediction,
        views=req.views,
        gradcam=req.gradcam,
        scorecard=req.scorecard,
    )
    safe_name = req.target_id.replace(" ", "_").replace("/", "_")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="HollowSpace_{safe_name}_dossier.pdf"'},
    )


@app.get("/api/v1/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    """Serve unified model comparison report + interactive Plotly PR/ROC/Calibration curves."""
    comp_path = ROOT / "artifacts/evaluation/model_comparison.json"
    if not comp_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not generated yet.")
    report = json.loads(comp_path.read_text(encoding="utf-8"))

    pred_files = {
        "dummy_stratified": ROOT / "artifacts/baselines/dummy_stratified_preds.npz",
        "logistic_regression_views": ROOT / "artifacts/baselines/logistic_regression_views_preds.npz",
        "lightgbm_physics": ROOT / "artifacts/baselines/lightgbm_physics_preds.npz",
        "astronet_1d": ROOT / "artifacts/checkpoints/astronet/predictions.npz",
        "astroresnet_1d_2view": ROOT / "artifacts/checkpoints/astroresnet_2view/predictions.npz",
        "astroresnet_1d": ROOT / "artifacts/checkpoints/astroresnet/predictions.npz",
    }
    curves: dict[str, Any] = {}
    for name, path in pred_files.items():
        if not path.exists():
            continue
        arr = np.load(path)
        y = arr["test_labels"].astype(np.int64)
        p = arr["test_probs"].astype(np.float64)
        prec, rec, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        cal_x, cal_y = [], []
        if name != "dummy_stratified":
            frac_pos, mean_pred = calibration_curve(y, np.clip(p, 0.0, 1.0), n_bins=8, strategy="quantile")
            cal_x = np.round(mean_pred, 4).tolist()
            cal_y = np.round(frac_pos, 4).tolist()
        curves[name] = {
            "pr_recall": np.round(rec, 4).tolist(),
            "pr_precision": np.round(prec, 4).tolist(),
            "roc_fpr": np.round(fpr, 4).tolist(),
            "roc_tpr": np.round(tpr, 4).tolist(),
            "cal_pred": cal_x,
            "cal_obs": cal_y,
        }

    return {"report": report, "curves": curves}


# Stage-2 HuggingFace Spaces / single-container support: serve built Next.js static UI when present
_FRONTEND_OUT = ROOT / "frontend" / "out"
if (_FRONTEND_OUT / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_OUT), html=True), name="frontend")
