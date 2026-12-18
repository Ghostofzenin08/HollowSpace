# 🪐 HollowSpace — Exoplanet Finder (1D CNN for NASA Kepler Light Curves)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Built a 1D CNN that detects exoplanet transits in NASA Kepler light curves, separating real planets from false positives like eclipsing binaries.**

**HollowSpace** is an end-to-end, scientifically rigorous PyTorch deep-learning pipeline for exoplanet transit vetting on **NASA Kepler Q1–Q17 Data Release 24 (DR24) Threshold Crossing Events (TCEs)**. Modeled on and extending Google Brain's **AstroNet** (*Shallue & Vanderburg, 2018*, [arXiv:1712.05044](https://arxiv.org/abs/1712.05044)) and NASA **ExoMiner** (*Valizadegan et al., 2022*), this project modernizes legacy TensorFlow 1.x / `pydl` tooling into a compact **Multi-View Residual 1D CNN (`AstroResNet-1D`)** with strict star-level (`kepid`) anti-leakage guarantees, **1D Grad-CAM** explainability, live out-of-sample **Kepler-90i** rediscovery, and an interactive **Streamlit** dashboard.

![Out-of-Sample Kepler-90i Recovery vs. Eclipsing Binary Rejection](artifacts/rediscovery/kepler90i_vs_eclipsing_binary.png)

---

## Key Engineering & Scientific Highlights

1. **Zero Star-Level Data Leakage (`827` Leaked Host Stars Eliminated):**
   Auditing NASA's live `q1_q17_dr24_tce` catalog (`20,367` total rows; `15,737` labeled TCEs across `9,865` unique stars, of which `4,360` host multiple TCEs) proved that AstroNet's original row-level 80/10/10 split leaks **827 stars** across Train/Test and **819 stars** across Train/Val. This codebase enforces `StratifiedGroupKFold` grouped strictly by `kepid`, isolates showcase planets (`KIC 11442793` Kepler-90, `KIC 4852528` Kepler-80, `KIC 11904151` Kepler-10) in `showcase_holdout`, and blocks NASA vetting-score leakage columns (`koi_score`, `av_pred_class`, `av_vf_*`).
2. **Modern Astrophysical Signal Processing (`Wotan` + 5 Physics Views):**
   Streams real NASA Kepler `PDCSAP_FLUX` in memory directly from STScI HTTPS (`archive.stsci.edu/pub/kepler/lightcurves/`, keeping disk footprint minimal without downloading 90 GB of raw FITS), applies transit-masked **Tukey's biweight** detrending (*Hippke et al., 2019*, [arXiv:1906.00966](https://arxiv.org/abs/1906.00966)), and extracts 5 deterministic median-binned views:
   - `global_view` (`2001` bins, full orbit `[-P/2, P/2)`)
   - `local_view` (`201` bins, zoomed `[-4D, +4D]`)
   - `odd_view` & `even_view` (`2 × 201` bins, **jointly normalized** to preserve odd-vs-even binary depth discrepancies)
   - `secondary_view` (`201` bins centered at phase `+0.5`, scaled by primary transit depth)
3. **Compact Multi-View Architecture (`AstroResNet-1D` vs. 2018 `AstroNet-1D`):**
   Replaces AstroNet's `10.5M`-parameter Flatten→Dense bottleneck with Residual SE Conv1D blocks + Dual Avg/Max Pooling + multi-channel `[local, odd, even]` & `secondary` towers (**`563,777` parameters — 18.7× smaller**), calibrated via post-hoc temperature scaling (`T = 1.435`).
4. **1D Grad-CAM Explainability & Out-of-Sample Kepler-90i Rediscovery:**
   Visualizes exact orbital phases driving predictions — highlighting U-shaped primary dips on planets (`Kepler-90i`: **`P(Planet) = 0.868`**) and locking onto eccentric secondary eclipses on held-out eclipsing binaries (`KIC 2973509`: **`P(Planet) = 0.116`**).

---

## Verified Benchmark Results (Local CPU Multi-View Subset: 217 Real NASA DR24 TCEs, 145 Unique Stars)

Evaluated strictly on the untouched **`kepid`-grouped Test set** (`n = 32` TCEs: `11 PC`, `17 AFP`, `4 NTP`; zero star overlap with Train/Val):

| Model | Params | Test PR-AUC (95% CI) | Test ROC-AUC (95% CI) | F1 | Recall @ 90% Prec | Brier | PC Recovery | AFP (EB) Rej. | NTP Rej. |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_stratified` | — | `0.318` `[0.173, 0.496]` | `0.422` `[0.254, 0.604]` | `0.261` | `0.000` | `0.531` | 27.3% | 52.9% | 75.0% |
| `astronet_1d` *(2018, 3-ens)* | 10.55M | `0.522` `[0.317, 0.843]` | `0.758` `[0.571, 0.917]` | `0.000` | `0.000` | `0.241` | 0.0% | 100.0% | 100.0% |
| `lightgbm_physics` | Trees | `0.747` `[0.504, 0.989]` | `0.905` `[0.783, 0.992]` | `0.769` | `0.000` | `0.128` | 90.9% | 70.6% | 100.0% |
| `logistic_regression_views` | 2,203 | `0.956` `[0.846, 1.000]` | `0.974` `[0.913, 1.000]` | `0.870` | `0.818` | `0.078` | 90.9% | 88.2% | 100.0% |
| **`astroresnet_1d` *(5-ens)*** | **564K** | **`0.972`** `[0.886, 1.000]` | **`0.983`** `[0.937, 1.000]` | **`0.880`** | **`0.909`** | **`0.078`** | **100.0%** | **82.4%** | **100.0%** |

> **Scaling to Full 15,737-TCE Catalog:** On 155 training TCEs locally, `AstroNet-1D`'s 10.5M unregularized parameters rapidly overfit while compact `AstroResNet-1D` reaches `0.983` ROC-AUC (`p = 0.002` paired bootstrap over `AstroNet-1D`, `p = 0.034` over `LightGBM`). To train the full 15,737-TCE 10-model ensemble on free GPU (reproducing Shallue & Vanderburg's `0.988` ROC-AUC), use [`notebooks/02_train_colab_gpu.ipynb`](notebooks/02_train_colab_gpu.ipynb) with either official DR24 TFRecords (`tfrecord_converter.py`) or full STScI streaming.

![Test PR, ROC, and Calibration Curves](artifacts/evaluation/model_comparison_curves.png)

---

## Out-of-Sample Live Rediscovery (Full Q0–Q17 NASA Telemetry)

| Target | KIC ID | True Class | Calibrated `P(Planet)` | Ensemble Std | Notes |
| :--- | ---: | :--- | ---: | ---: | :--- |
| **Kepler-90i** | `11442793` | Confirmed Planet (`PC`) | **`0.8684`** | `± 0.2366` | Strictly unseen; S/N 8.7; Local Grad-CAM locks onto U-shaped primary dip |
| **Kepler-10b** | `11904151` | Confirmed Planet (`PC`) | **`0.5653`** | `± 0.2980` | Strictly unseen rocky super-Earth (`P = 0.837 d`) |
| **Held-Out EB** | `2973509` | Eclipsing Binary (`AFP`) | **`0.1157`** | `± 0.2649` | Cleanly rejected; Global Grad-CAM fires directly on eccentric secondary eclipse (`phase +0.43`) |
| **Held-Out AFP** | `11409698` | Astro FP (`AFP`) | `0.5618` | `± 0.2968` | Borderline FP; illustrates known photometry-only limit where background EBs need centroid offsets |

---

## Quickstart

```powershell
# 0. Clone HollowSpace
git clone https://github.com/Ghostofzenin08/HollowSpace.git
cd HollowSpace

# 1. Create isolated Python 3.12 environment (CPU-only PyTorch wheel for lean local footprint)
uv sync --python 3.12 --link-mode=copy

# 2. Run unit & anti-leakage tests
.venv\Scripts\pytest.exe -p no:cacheprovider tests/ -v

# 3. Fetch NASA Kepler DR24 TCE catalog via TAP and generate strict kepid-grouped splits
.venv\Scripts\python.exe -m exoplanet_finder.data.tap_catalog --config configs/data.yaml
.venv\Scripts\python.exe -m exoplanet_finder.data.splits --config configs/data.yaml

# 4. Stream real multi-view Kepler light curves from STScI (zero raw FITS kept on disk)
.venv\Scripts\python.exe -m exoplanet_finder.data.mast_stream --config configs/data.yaml --max-tces 260 --max-quarters 6 --workers 6

# 5. Train baselines, AstroResNet-1D, and AstroNet-1D ensembles
.venv\Scripts\python.exe -m exoplanet_finder.models.baselines --h5-path data/processed/multiview_dr24.h5
.venv\Scripts\python.exe -m exoplanet_finder.training.train --config configs/astroresnet_multiview.yaml --h5-path data/processed/multiview_dr24.h5 --ensemble-size 5 --epochs 35
.venv\Scripts\python.exe -m exoplanet_finder.training.train --config configs/astronet_baseline.yaml --h5-path data/processed/multiview_dr24.h5 --ensemble-size 3 --epochs 25

# 6. Run evaluation report + live out-of-sample Kepler-90i rediscovery
.venv\Scripts\python.exe -m exoplanet_finder.evaluation.error_analysis
.venv\Scripts\python.exe -m exoplanet_finder.evaluation.rediscovery --checkpoint-dir artifacts/checkpoints/astroresnet

# 7. Launch interactive Streamlit Exoplanet Finder app
.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

---

## Repository Structure

- `configs/` — Centralized YAML configs (`data.yaml`, `astronet_baseline.yaml`, `astroresnet_multiview.yaml`).
- `src/exoplanet_finder/data/` — NASA TAP catalog fetcher, `kepid`-grouped splitter, `wotan` + 5-view signal processor, pure-Python TFRecord-to-HDF5 converter, parallel STScI/Lightkurve streamer, non-leaking physics features, and PyTorch Dataset.
- `src/exoplanet_finder/models/` — Non-DL baselines, faithful `AstroNet1D`, compact multi-view `AstroResNet1D`, ensemble wrapper, and temperature scaling.
- `src/exoplanet_finder/training/` — Hardware-agnostic PyTorch trainer (`BCE`/`Focal`, AMP, cosine LR, Val PR-AUC early stopping).
- `src/exoplanet_finder/evaluation/` — Metrics + 95% bootstrap CIs, AFP/NTP/SNR slice analysis, 1D Grad-CAM, and live Kepler-90i rediscovery.
- `app/streamlit_app.py` — 3-tab interactive explorer (Test Set Inspector, Live MAST Lookup, Benchmark Dashboard).
- `notebooks/` — Narrative EDA (`01_eda_kepler_dr24.ipynb`) and 1-click Colab/Kaggle T4 GPU trainer (`02_train_colab_gpu.ipynb`).
- `tests/` — 13 unit tests covering zero star leakage, synthetic transit/EB view physics, TFRecord roundtrip, model forward/backward, bootstrap CIs, and 1D Grad-CAM bounds.

---

## License

Released under the [MIT License](LICENSE) © 2026 Ghostofzenin08.
