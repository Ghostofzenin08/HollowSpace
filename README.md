# HollowSpace

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Transit detection & vetting for NASA Kepler, TESS, and custom `.csv` / `.fits` light curves.

![Interactive BLS Periodogram Peak Selection with Live Folded Transit and 1D Grad-CAM Saliency on Kepler-10b](artifacts/demo/bls_refold_gradcam.gif)

*Live capture on real NASA Kepler photometry (`KIC 11904151` / `Kepler-10b`): clicking peaks on the BLS periodogram (`1.675 d` 2× harmonic → `5.18 d` off-peak noise → `0.8375 d` fundamental) triggers real-time phase re-folding, 5× ONNX `AstroResNet-1D` scoring, and 1D Grad-CAM saliency updates.*

---

## Overview

HollowSpace is a photometric transit search and candidate vetting stack inspired by **AstroNet** (*Shallue & Vanderburg, 2018*, [arXiv:1712.05044](https://arxiv.org/abs/1712.05044)) and **ExoMiner++** (*Valizadegan et al., 2025*, [arXiv:2502.09790](https://arxiv.org/abs/2502.09790)). It combines:

- **Signal discovery:** Zero-ephemeris Box Least Squares (BLS) or Transit Least Squares (TLS) periodogram search with iterative multi-planet peeling, or manual folding at a known `(P, t0, duration)`.
- **Neural vetting:** A 5-member `AstroResNet-1D` ensemble (564K params) trained across all `15,737` labeled Kepler DR24 TCEs and exported to ONNX Runtime (`max_parity_diff = 5.72e-06`, `batch_max_prob_diff = 2.98e-07` vs. PyTorch; `2.64 ms`/member CPU latency) operating on 5 phase-folded photometric views (global, local, odd, even, secondary) with 1D Grad-CAM saliency.
- **Physical diagnostics:** A 6-check vetting scorecard (transit geometry, odd/even depth match, secondary eclipse, centroid offset, multi-transit consistency, periodogram harmonic alias), on-demand Target Pixel File (TPF) in-transit difference images, and 1-page vector PDF vetting dossiers.
- **Interactive web UI:** A Next.js + Plotly frontend with pre-computed static JSON bundles for the 4 showcase targets (`Kepler-90i`, `Kepler-10b`, `KIC 2973509`, `TOI-700`) so first paint loads interactively in `<100 ms` while the FastAPI backend warms silently for custom star searches and `.csv` / `.fits` uploads.

---

## How the Pipeline Works

```text
  NASA MAST (Kepler / TESS)  or  Custom .csv / .fits light curves
                               │
                               ▼
              Gap Splitting & Biweight Detrending
                               │
                               ▼
         BLS / TLS Periodogram Search + Peeling  ◄── or Manual (P, t0, dur)
                               │
                               ▼
           Phase Folding & 5-View Median Binning
     [ Global 2001 | Local 201 | Odd 201 | Even 201 | Secondary 201 ]
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
     5x AstroResNet-1D (ONNX)        6-Check Physics Scorecard
     Calibrated P(Planet) ± σ        U/V shape, Odd/Even, Secondary,
     + 1D Saliency (Grad-CAM)        Centroid, Multi-Transit, Alias
               │                               │
               └───────────────┬───────────────┘
                               ▼
           Next.js + Plotly UI  (Static Presets + Live SSE)
           + On-Demand TPF Pixel Difference & PDF Dossier
```

Core modules:

- **Data & preprocessing:** `src/exoplanet_finder/data/mission_loader.py`, `preprocessing.py`, `diagnostics.py`, `splits.py`
- **Blind transit search:** `src/exoplanet_finder/search/blind_search.py`
- **Models & ONNX inference:** `src/exoplanet_finder/models/astroresnet.py`, `src/exoplanet_finder/models/astronet.py`, `src/exoplanet_finder/inference/onnx_ensemble.py`
- **Diagnostics & reporting:** `src/exoplanet_finder/evaluation/pixel_diagnostics.py`, `report_pdf.py`, `gradcam.py`
- **API & UI:** `backend/main.py`, `frontend/src/app/page.tsx`, `frontend/public/presets/*.json`

---

## Benchmarks & Honest Limitations

### Dataset & Split Transparency

NASA's `q1_q17_dr24_tce` catalog contains `20,367` TCEs (`15,737` labeled across `9,865` unique stars and `4,630` unlabeled `UNK` rows). Naive row-level splitting leaks **827 host stars** across train and test. HollowSpace enforces strict host-star grouping (`StratifiedGroupKFold` by `kepid`) and isolates `Kepler-90`, `Kepler-80`, and `Kepler-10` in a separate `showcase_holdout` (`8` TCEs / `3` stars).

All 6 Option B models were trained and evaluated on the **full 15,737-TCE / 9,865-star DR24 cohort** (Kaggle `2x Tesla T4` FP16 via `scripts/dr24_extract.py` and `scripts/dr24_train.py`), with validation-fold temperature scaling (`T = 0.902` for winning 5-view `AstroResNet-1D`):

| Split | TCEs | Unique Stars (`kepid`) | PC (Planet) | AFP (Astrophysical FP) | NTP (Non-Transiting) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Train** | 12,585 | 7,891 | 2,874 | 7,678 | 2,033 |
| **Validation** | 1,572 | 988 | 359 | 959 | 254 |
| **Test (Held-Out)** | 1,572 | 983 | 359 | 959 | 254 |
| **Showcase Holdout** | 8 | 3 | 8 | 0 | 0 |
| **Total Labeled** | **15,737** | **9,865** | **3,600** | **9,596** | **2,541** |

### Held-Out Test Results (`n = 1,572` TCEs / `983` Stars, 1,000-Resample Star-Cluster 95% Bootstrap CIs)

| Model | Params | Test PR-AUC (95% CI) | Test ROC-AUC (95% CI) | F1 | ECE | Brier | PC Rec. (n=359) | AFP Rej. (n=959) | NTP Rej. (n=254) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_stratified` | — | `0.229` `[0.201, 0.261]` | `0.503` `[0.479, 0.529]` | `0.235` | `0.352` | `0.352` | 23.7% | 76.4% | 78.7% |
| `logistic_regression_views` | 2,203 | `0.771` `[0.717, 0.822]` | `0.917` `[0.899, 0.932]` | `0.733` | `0.032` | `0.092` | 70.2% | 93.2% | 95.3% |
| `lightgbm_physics` | Trees | `0.952` `[0.932, 0.968]` | `0.982` `[0.972, 0.989]` | **`0.916`** | `0.015` | `0.034` | **94.4%** | **95.8%** | 99.2% |
| `astronet_1d` *(5-ens, BN)* | 10.59M | `0.950` `[0.931, 0.965]` | `0.980` `[0.971, 0.988]` | `0.884` | `0.053` | `0.045` | 93.0% | 93.7% | 98.8% |
| `astroresnet_1d_2view` *(5-ens)* | 536K | `0.957` `[0.940, 0.973]` | `0.986` `[0.978, 0.991]` | `0.901` | **`0.011`** | **`0.033`** | 91.6% | 95.7% | **99.6%** |
| **`astroresnet_1d` *(5-view / ONNX)*** | **564K** | **`0.960`** `[0.942, 0.974]` | **`0.987`** `[0.982, 0.992]` | **`0.901`** | `0.013` | **`0.033`** | 91.6% | 95.7% | **99.6%** |

Out-of-sample rediscovery checks (`artifacts/rediscovery/rediscovery_results.json`, full Q0–Q17 Kepler photometry):
- `Kepler-90i` (`KIC 11442793`, PC): `P(Planet) = 0.9124 ± 0.0343` *(pre-computed UI preset: `0.860 ± 0.077`)*
- `Kepler-10b` (`KIC 11904151`, PC): `P(Planet) = 0.8116 ± 0.1144` *(6-quarter blind UI preset: `0.583 ± 0.178`)*
- `KIC 2973509_01` (AFP, eccentric eclipsing binary): `P(Planet) = 0.0002 ± 0.0007` *(decisively rejected)*
- `KIC 11409698_01` (AFP, eclipsing binary): `P(Planet) = 0.0015 ± 0.0034` *(cleanly rejected)*

![Out-of-Sample Kepler-90i Recovery vs. Eclipsing Binary Rejection](artifacts/rediscovery/kepler90i_vs_eclipsing_binary.png)

### Honest Limitations

1. **Full-cohort significance vs. 2-view & physics-engineered GBDT:** Paired star-cluster bootstrap testing (`n = 1,572` TCEs / `983` stars) confirms 5-view `astroresnet_1d` decisively outperforms `logistic_regression_views` (`+0.187` PR-AUC, `95% CI [+0.144, +0.236], p = 0.000`) and full-scale BatchNorm `astronet_1d` (`+0.010` PR-AUC, `95% CI [+0.002, +0.019], p = 0.014`). However, its `+0.0021` PR-AUC edge over 2-view `astroresnet_1d_2view` (`p = 0.466`, same `95.7%` AFP rejection at `0.5`) and `+0.0080` PR-AUC edge over domain-engineered `lightgbm_physics` (`p = 0.254`) are not statistically separated at `n = 1,572`.
2. **Kepler-only training weights (zero-shot on TESS and custom uploads):** The deployed ONNX weights were trained strictly on Kepler long-cadence (~29.4 min) views. TESS 2-minute SPOC light curves and custom `.csv` / `.fits` light curves are scored zero-shot without TESS-specific retraining or noise-profile calibration.
3. **Ensemble variance & diagnostic cross-checks:** Shallow or short-baseline signals (such as 6-quarter blind `Kepler-10b` or `TOI-700` 2-sector blind BLS) can exhibit elevated member disagreement (`±0.11–0.18`) or zero-shot noise rejection (`0.000`). Model probabilities should always be interpreted alongside the 6-check physics scorecard and TPF pixel difference diagnostic.

---

## Quickstart

Requires Python `3.12+` with [`uv`](https://docs.astral.sh/uv/) and Node.js `20+`.

```bash
# 1. Clone and install Python dependencies
git clone https://github.com/Ghostofzenin08/HollowSpace.git
cd HollowSpace
uv sync --python 3.12

# 2. Run the test suite (preprocessing, leakage checks, blind search, ONNX parity, API)
uv run pytest

# 3. Install and build the Next.js static frontend
cd frontend
npm install
npm run build
cd ..

# 4. Run the FastAPI + ONNX server (serves API and built UI on http://127.0.0.1:8000)
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Optional workflows:
- **Frontend dev server with hot reload:** run `npm run dev` inside `frontend/` (serves on `http://localhost:3000`, talking to the API on `:8000`).
- **Regenerate static showcase presets:** `uv run python scripts/generate_static_presets.py` writes the 4 pre-computed JSON bundles to `frontend/public/presets/`.
- **Full DR24 extraction & GPU ablation (Kaggle free tier / Colab):** run `scripts/dr24_extract.py` (`notebooks/04_kaggle_dr24_extract.ipynb`) followed by `scripts/dr24_train.py` (`notebooks/05_kaggle_dr24_train.ipynb`).

---

## License

Released under the [MIT License](LICENSE).
