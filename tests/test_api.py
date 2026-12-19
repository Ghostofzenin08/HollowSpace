"""Automated FastAPI TestClient suite for HollowSpace v2 API endpoints."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_presets_and_benchmarks() -> None:
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_ensemble_members"] >= 1

    r_pre = client.get("/api/v1/presets")
    assert r_pre.status_code == 200
    assert len(r_pre.json()["presets"]) >= 4

    r_bench = client.get("/api/v1/benchmarks")
    assert r_bench.status_code == 200
    assert "astroresnet_1d" in r_bench.json()["report"]["models"]
    assert "astroresnet_1d" in r_bench.json()["curves"]


def test_catalog_test_and_unk_endpoints() -> None:
    r = client.get("/api/v1/catalog/test?limit=5")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) > 0

    h5_idx = items[0]["h5_idx"]
    r_det = client.get(f"/api/v1/catalog/test/{h5_idx}")
    assert r_det.status_code == 200
    det = r_det.json()
    assert len(det["views"]["global_view"]) == 2001
    assert len(det["gradcam"]["local_cam"]) == 201
    assert len(det["scorecard"]) == 6

    r_unk = client.get("/api/v1/catalog/unk-leaderboard?limit=5")
    assert r_unk.status_code == 200
    assert r_unk.json()["total_unk_catalog"] == 4630


def test_upload_blind_search_refold_and_pdf_export() -> None:
    rng = np.random.default_rng(77)
    t = np.arange(0.0, 45.0, 0.02043)
    p, t0, dur = 3.5, 1.2, 2.4 / 24.0
    folded = ((t - t0 + 0.5 * p) % p) - 0.5 * p
    f = 1.0 - np.where(np.abs(folded) <= 0.5 * dur, 0.004, 0.0) + rng.normal(0.0, 0.0002, len(t))
    csv_bytes = ("time,flux\n" + "\n".join(f"{ti:.6f},{fi:.6f}" for ti, fi in zip(t, f, strict=True))).encode()

    r_up = client.post(
        "/api/v1/analyze/upload",
        files={"file": ("synthetic_planet.csv", csv_bytes, "text/csv")},
        data={"mode": "blind"},
    )
    assert r_up.status_code == 200, r_up.text
    res = r_up.json()
    assert abs(res["ephemeris"]["period"] - 3.5) / 3.5 < 0.03
    assert len(res["candidates"]) >= 1
    assert len(res["scorecard"]) == 6

    # Test instant interactive re-fold against cached upload (including optimize_t0 lock)
    r_fold = client.post(
        "/api/v1/analyze/fold",
        json={
            "cache_key": res["cache_key"],
            "period": 3.5,
            "t0": 1.2,
            "duration_hours": 2.4,
            "optimize_t0": True,
        },
    )
    assert r_fold.status_code == 200
    assert abs(r_fold.json()["ephemeris"]["period"] - 3.5) < 0.1

    # Test 1-click PDF Vetting Dossier export
    r_pdf = client.post(
        "/api/v1/report/pdf",
        json={
            "target_id": res["target_id"],
            "mission": res["mission"],
            "ephemeris": res["ephemeris"],
            "prediction": res["prediction"],
            "views": res["views"],
            "gradcam": res["gradcam"],
            "scorecard": res["scorecard"],
        },
    )
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content[:4] == b"%PDF"
