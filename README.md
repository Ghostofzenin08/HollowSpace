# 🪐 HollowSpace v2 — Exoplanet Discovery & Multi-Modal ML Vetting Workbench

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Built an end-to-end 1D CNN & interactive Mission Control workbench that discovers and vets exoplanet transits in NASA Kepler, TESS, and custom light curves—separating real planets from eclipsing binaries with blind BLS/TLS search, ONNX Runtime inference, 1D Grad-CAM, and pixel diagnostics.**

**HollowSpace v2** evolves Google Brain's **AstroNet** (*Shallue & Vanderburg, 2018*, [arXiv:1712.05044](https://arxiv.org/abs/1712.05044)) and NASA **ExoMiner++** (*Valizadegan et al., 2025*, [arXiv:2502.09790](https://arxiv.org/abs/2502.09790)) into a **mission-agnostic, browser-native discovery platform** (**Kepler + TESS + Custom CSV/FITS + PLATO-ready**), combining a compact PyTorch/ONNX ensemble, zero-ephemeris blind periodogram search with multi-planet peeling, a 6-check Traffic-Light Physics Scorecard, TPF Pixel Difference Images, printable 1-page PDF Vetting Dossiers, and a responsive **Next.js + Tailwind + Plotly WebGL** Mission Control UI.

![Out-of-Sample Kepler-90i Recovery vs. Eclipsing Binary Rejection](artifacts/rediscovery/kepler90i_vs_eclipsing_binary.png)

---

## What's New in HollowSpace v2 (MVPs 5–10)

| MVP | Capability | Key Modules |
| :--- | :--- | :--- |
| **MVP 5** | **Zero-Ephemeris Blind Search + Multi-Mission Loader:** Enter any star (`Kepler-90`, `KIC`, `TIC`, `TOI-700`) or drag-and-drop `.csv`/`.fits`; runs Astropy **BLS** / **TLS** + iterative multi-planet peeling automatically. | `src/exoplanet_finder/data/mission_loader.py`, `src/exoplanet_finder/search/blind_search.py` |
| **MVP 6** | **ExoMiner++-Inspired Multi-Modal Model (`AstroResNet-v2`):** Adds **Flux Trend**, **Unfolded Local Transits**, **Local Periodogram**, **Centroid Motion**, Modality Dropout, Branch Attribution, and `Precision@k` metrics + full-scale Kepler/TESS GPU trainer. | `src/exoplanet_finder/data/diagnostics.py`, `src/exoplanet_finder/models/astroresnet_v2.py`, `notebooks/03_train_kepler_tess_v2.ipynb` |
| **MVP 7** | **ONNX Runtime + FastAPI Async & SSE Backend:** Verified `4.77e-06` max parity vs. PyTorch, sub-40ms CPU ONNX inference, live **Server-Sent Events** progress streaming, instant `< 100 ms` interactive re-folding, and SQLite LRU photometry cache. | `src/exoplanet_finder/inference/onnx_export.py`, `onnx_ensemble.py`, `backend/main.py` |
| **MVP 8** | **Responsive Next.js + Tailwind + Plotly WebGL Mission Control UI:** 60 FPS WebGL timeline zoom/pan, **clickable BLS periodogram** that live-refolds light curves, toggleable **1D Grad-CAM**, Traffic-Light Physics Scorecard, Held-Out Test Explorer, and **4,630-Star DR24 `UNK` Planet Hunter**. | `frontend/src/app/page.tsx`, `frontend/src/components/*` |
| **MVP 9** | **LATTE-Style Pixel Diagnostics & PDF Vetting Dossier:** On-demand Target Pixel File (`In-Transit − Out-of-Transit`) difference heatmaps + 1-click vector PDF Vetting Dossier downloads. | `src/exoplanet_finder/evaluation/pixel_diagnostics.py`, `report_pdf.py` |
| **MVP 10** | **Render-First + HuggingFace Spaces Deployment & CI:** 1-click Render Blueprint (`render.yaml`), lean CPU `Dockerfile`, Stage-2 `Dockerfile.hf` (single-container port `7860`), and GitHub Actions CI. | `render.yaml`, `Dockerfile`, `Dockerfile.hf`, `.github/workflows/ci.yml` |

---

## Verified ML Benchmark Results (Zero-Leakage `kepid`-Grouped NASA DR24 Holdout)

Auditing NASA's live `q1_q17_dr24_tce` catalog (`20,367` total rows; `15,737` labeled TCEs across `9,865` stars) revealed that naive row-level splitting leaks **827 host stars** across Train/Test. HollowSpace enforces `StratifiedGroupKFold` grouped strictly by `kepid` and isolates `Kepler-90`, `Kepler-80`, and `Kepler-10` in `showcase_holdout`:

| Model | Params | Disk (1 model) | Test PR-AUC (95% CI) | Test ROC-AUC (95% CI) | F1 | PC Recovery | AFP (EB) Rej. | NTP Rej. |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `dummy_stratified` | — | — | `0.318` `[0.173, 0.496]` | `0.422` `[0.254, 0.604]` | `0.261` | 27.3% | 52.9% | 75.0% |
| `astronet_1d` *(2018, 3-ens)* | 10.55M | 40.25 MB | `0.522` `[0.317, 0.843]` | `0.758` `[0.571, 0.917]` | `0.000` | 0.0% | 100.0% | 100.0% |
| `lightgbm_physics` | Trees | — | `0.747` `[0.504, 0.989]` | `0.905` `[0.783, 0.992]` | `0.769` | 90.9% | 70.6% | 100.0% |
| `logistic_regression_views` | 2,203 | — | `0.956` `[0.846, 1.000]` | `0.974` `[0.913, 1.000]` | `0.870` | 90.9% | 88.2% | 100.0% |
| **`astroresnet_1d` *(5-ens / ONNX)*** | **564K** | **2.22 MB** | **`0.972`** `[0.886, 1.000]` | **`0.983`** `[0.937, 1.000]` | **`0.880`** | **100.0%** | **82.4%** | **100.0%** |

### Out-of-Sample Live Rediscovery (Full Q0–Q17 NASA Telemetry)
- **Kepler-90i (`KIC 11442793`, strictly unseen):** **`P(Planet) = 0.868 ± 0.237`** (Local 1D Grad-CAM locks onto the U-shaped transit dip).
- **Kepler-10b (`KIC 11904151`, strictly unseen):** **`P(Planet) = 0.565 ± 0.298`**.
- **Held-Out Eccentric Eclipsing Binary (`KIC 2973509`):** **`P(Planet) = 0.116 ± 0.265`** (Global 1D Grad-CAM fires directly on the eccentric secondary eclipse at phase `+0.43`).

---

## Local Quickstart (Mission Control UI + FastAPI/ONNX Backend)

```powershell
# 1. Clone and sync Python 3.12 environment
git clone https://github.com/Ghostofzenin08/HollowSpace.git
cd HollowSpace
uv sync --python 3.12 --link-mode=copy

# 2. Run all 23 automated unit, anti-leakage, blind-search, ONNX parity & API tests
.venv\Scripts\pytest.exe -p no:cacheprovider tests/ -v

# 3. Build the Next.js static frontend once (or run `npm.cmd run dev` for hot reload on :3000)
cd frontend
npm.cmd install
npm.cmd run build
cd ..

# 4. Launch HollowSpace v2 (FastAPI + ONNX Runtime + built Next.js UI on http://localhost:8000)
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

*(The original Streamlit dashboard also remains available via `.\.venv\Scripts\streamlit.exe run app/streamlit_app.py`.)*

---

## Deployment Guide

### Stage 1 — Render (Recommended First)
This repository ships a ready-to-deploy **[`render.yaml`](render.yaml)** Blueprint:
1. Push your latest commits to GitHub (`Ghostofzenin08/HollowSpace`).
2. In the **Render Dashboard**, choose **New → Blueprint** and connect `Ghostofzenin08/HollowSpace`.
3. Render automatically provisions two free services:
   - **`hollowspace-api`** (Docker Web Service running FastAPI + ONNX Runtime with `/api/v1/health` check).
   - **`hollowspace-web`** (Free Global CDN Static Site built from `frontend/` automatically wired to `hollowspace-api` via `NEXT_PUBLIC_API_URL`).

### Stage 2 — HuggingFace Spaces (Single-Container Docker)
Use **[`Dockerfile.hf`](Dockerfile.hf)** to deploy both the Next.js UI and FastAPI/ONNX API in a single HuggingFace Docker Space on port `7860`:
1. Create a new HuggingFace Space → SDK: **Docker (Blank)**.
2. Copy/rename `Dockerfile.hf` → `Dockerfile` (or sync the repo with `app_port: 7860` in the Space `README.md` YAML header).

---

## Scaling Model Training to Full 15,737 Kepler DR24 + TESS Catalog
To close the training-scale gap against NASA ExoMiner++ on a free T4 GPU and export updated ONNX weights, run **[`notebooks/03_train_kepler_tess_v2.ipynb`](notebooks/03_train_kepler_tess_v2.ipynb)** in Google Colab or Kaggle.

---

## License

Released under the [MIT License](LICENSE) © 2026 Ghostofzenin08.
