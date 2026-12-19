# HollowSpace

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Transit detection & vetting for NASA Kepler, TESS, and custom `.csv` / `.fits` light curves.

![Interactive BLS Periodogram Peak Selection with Live Folded Transit and 1D Grad-CAM Saliency on Kepler-10b](artifacts/demo/bls_refold_gradcam.gif)

*Live capture on real NASA Kepler photometry (`KIC 11904151` / `Kepler-10b`): clicking peaks on the BLS periodogram (`1.675 d` 2× harmonic → `5.18 d` off-peak noise → `0.8375 d` fundamental) triggers real-time phase re-folding, 5× ONNX `AstroResNet-1D` scoring, and 1D Grad-CAM saliency updates.*

---

## Overview

HollowSpace is a photometric transit search and candidate vetting stack inspired by **AstroNet** (*Shallue & Vanderburg, 2018*, [arXiv:1712.05044](https://arxiv.org/abs/1712.05044)) and **ExoMiner++** (*Valizadegan et al., 2025*, [arXiv:2502.09790](https://arxiv.org/abs/2502.09790)). It combines:

- **Signal discovery:** Zero-ephemeris Box Least Squares (BLS) or Transit Least Squares (TLS) periodogram search with iterative multi-planet peeling, or manual folding at a known `(P, t0, duration)`.
- **Neural vetting:** A 5-member `AstroResNet-1D` ensemble exported to ONNX Runtime (`max_parity_diff = 4.77e-06` vs. PyTorch) operating on 5 phase-folded photometric views (global, local, odd, even, secondary) with 1D Grad-CAM saliency.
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

NASA's `q1_q17_dr24_tce` catalog contains `20,367` TCEs (`15,737` labeled across `9,865` unique stars and `4,630` unlabeled `UNK` rows). Naive row-level splitting leaks **827 host stars** across train and test. HollowSpace enforces strict host-star grouping (`StratifiedGroupKFold` by `kepid`) and isolates `Kepler-90`, `Kepler-80`, and `Kepler-10` in a separate `showcase_holdout`.

The benchmarked multi-view HDF5 dataset (`data/processed/multiview_dr24.h5`) consists of **217 TCEs across 145 unique Kepler stars**:

| Split | TCEs | Unique Stars (`kepid`) | PC (Planet) | AFP (Astrophysical FP) | NTP (Non-Transiting) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Train** | 155 | 105 | 68 | 63 | 24 |
| **Validation** | 30 | 19 | 14 | 14 | 2 |
| **Test (Held-Out)** | 32 | 21 | 11 | 17 | 4 |
| **Total** | **217** | **145** | **93** | **94** | **30** |

### Held-Out Test Results (`n = 32` TCEs / `21` Stars, 1,000-Resample 95% Bootstrap CIs)

| Model | Params | Test PR-AUC (95% CI) | Test ROC-AUC (95% CI) | F1 | Brier | PC Rec. (n=11) | AFP Rej. (n=17) | NTP Rej. (n=4) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `dummy_stratified` | — | `0.318` `[0.173, 0.496]` | `0.422` `[0.254, 0.604]` | `0.261` | `0.531` | 27.3% | 52.9% | 75.0% |
| `astronet_1d` *(3-ens)* | 10.55M | `0.522` `[0.317, 0.843]` | `0.758` `[0.571, 0.917]` | `0.000` | `0.241` | 0.0% | 100.0% | 100.0% |
| `lightgbm_physics` | Trees | `0.747` `[0.504, 0.989]` | `0.905` `[0.783, 0.992]` | `0.769` | `0.128` | 90.9% | 70.6% | 100.0% |
| `logistic_regression_views` | 2,203 | `0.956` `[0.846, 1.000]` | `0.974` `[0.913, 1.000]` | `0.870` | `0.078` | 90.9% | 88.2% | 100.0% |
| **`astroresnet_1d` *(5-ens / ONNX)*** | **564K** | **`0.972`** `[0.886, 1.000]` | **`0.983`** `[0.937, 1.000]` | **`0.880`** | **`0.078`** | **100.0%** | **82.4%** | **100.0%** |

Out-of-sample rediscovery checks (`artifacts/rediscovery/rediscovery_results.json`, Q0–Q17 Kepler photometry):
- `Kepler-90i` (`KIC 11442793`, PC): `P(Planet) = 0.868 ± 0.237`
- `Kepler-10b` (`KIC 11904151`, PC): `P(Planet) = 0.565 ± 0.298`
- `KIC 2973509_01` (AFP, eccentric eclipsing binary): `P(Planet) = 0.116 ± 0.265`
- `KIC 11409698_01` (AFP, eclipsing binary): `P(Planet) = 0.562 ± 0.297` *(misclassified above 0.5 threshold)*

![Out-of-Sample Kepler-90i Recovery vs. Eclipsing Binary Rejection](artifacts/rediscovery/kepler90i_vs_eclipsing_binary.png)

### Honest Limitations

1. **Small evaluation cohort (`n = 32` test TCEs):** Because the held-out test set has only 32 TCEs (21 host stars), bootstrap confidence intervals are wide. Paired bootstrap testing confirms `astroresnet_1d` significantly outperforms `lightgbm_physics` (`p = 0.034`) and `astronet_1d` (`p = 0.002`, whose 10.55M parameters collapse on 155 training TCEs), but its `+0.017` PR-AUC gain over the linear `logistic_regression_views` baseline is **not statistically significant** (`95% CI [-0.014, +0.083], p = 0.622`). Scaling training to the full 15,737-TCE DR24 catalog (via `scripts/modal_dr24.py`) is required to establish definitive neural gains.
2. **Kepler-only training weights (zero-shot on TESS and custom uploads):** The deployed ONNX weights were trained strictly on Kepler long-cadence (~29.4 min) views. TESS 2-minute SPOC light curves and custom `.csv` / `.fits` light curves are scored zero-shot without TESS-specific retraining or noise-profile calibration.
3. **Ensemble variance & false-positive edge cases:** On lower-SNR or grazing systems, member disagreement can be substantial (e.g., `±0.24–0.30`), and some eclipsing binaries without deep secondary eclipses (like `KIC 11409698_01`) still score above `0.5`. Model scores should be interpreted alongside the 6-check physics scorecard and TPF pixel difference diagnostic.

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

---

## License

Released under the [MIT License](LICENSE).
