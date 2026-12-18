"""Interactive Streamlit Dashboard for Exoplanet Finder (1D CNN on NASA Kepler Light Curves).

Uses lazy imports for heavy astronomy/ML libraries (lightkurve, wotan/numba, torch)
so the UI shell renders immediately on cold start without a blank loading screen.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

st.set_page_config(
    page_title="Exoplanet Finder — 1D CNN Transit Vetter",
    page_icon="🪐",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]


@st.cache_data
def load_data_cfg() -> dict[str, Any]:
    with (ROOT / "configs/data.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@st.cache_resource(show_spinner="Loading PyTorch 1D CNN ensemble...")
def load_ensemble(ckpt_dir_str: str) -> Any | None:
    p = Path(ckpt_dir_str)
    meta_path = p / "ensemble_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not all((p / ckpt_name).exists() for ckpt_name in meta.get("checkpoints", [])):
        return None
    from exoplanet_finder.models.ensemble import ExoplanetEnsemble

    return ExoplanetEnsemble.from_checkpoint_dir(p, device="cpu")


@st.cache_data
def load_test_catalog(h5_path_str: str) -> pd.DataFrame | None:
    p = Path(h5_path_str)
    if not p.exists():
        return None
    with h5py.File(p, "r") as hf:
        splits = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in hf["split"][:]]
        idx = [i for i, s in enumerate(splits) if s == "test"]
        if not idx:
            idx = list(range(len(splits)))
        rows = []
        for i in idx:
            rows.append(
                {
                    "h5_idx": i,
                    "tce_id": hf["tce_id"][i].decode("utf-8")
                    if isinstance(hf["tce_id"][i], bytes)
                    else str(hf["tce_id"][i]),
                    "kepid": int(hf["kepid"][i]),
                    "av_training_set": hf["av_training_set"][i].decode("utf-8")
                    if isinstance(hf["av_training_set"][i], bytes)
                    else str(hf["av_training_set"][i]),
                    "label": int(hf["label"][i]),
                    "period": float(hf["tce_period"][i]) if "tce_period" in hf else np.nan,
                    "duration_h": float(hf["tce_duration"][i]) if "tce_duration" in hf else np.nan,
                    "snr": float(hf["tce_model_snr"][i]) if "tce_model_snr" in hf else np.nan,
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Running 1D CNN inference & 1D Grad-CAM...")
def score_and_explain_h5_row(
    h5_path_str: str,
    ckpt_dir_str: str,
    h5_idx: int,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, np.ndarray]]:
    from exoplanet_finder.evaluation.gradcam import compute_ensemble_gradcam

    ensemble = load_ensemble(ckpt_dir_str)
    with h5py.File(h5_path_str, "r") as hf:
        has_mv = "odd_view" in hf
        views_dict = {
            "global_view": hf["global_view"][h5_idx].astype(np.float32),
            "local_view": hf["local_view"][h5_idx].astype(np.float32),
            "odd_view": hf["odd_view"][h5_idx].astype(np.float32)
            if has_mv
            else hf["local_view"][h5_idx].astype(np.float32),
            "even_view": hf["even_view"][h5_idx].astype(np.float32)
            if has_mv
            else hf["local_view"][h5_idx].astype(np.float32),
            "secondary_view": hf["secondary_view"][h5_idx].astype(np.float32)
            if has_mv
            else np.zeros(201, dtype=np.float32),
        }

    pred = ensemble.predict_views(
        views_dict["global_view"],
        views_dict["local_view"],
        views_dict["odd_view"],
        views_dict["even_view"],
        views_dict["secondary_view"],
    )
    cams = compute_ensemble_gradcam(
        ensemble,
        views_dict["global_view"],
        views_dict["local_view"],
        views_dict["odd_view"],
        views_dict["even_view"],
        views_dict["secondary_view"],
    )
    return views_dict, pred, cams


def render_views_with_gradcam(
    views_dict: dict[str, np.ndarray],
    global_cam: np.ndarray,
    local_cam: np.ndarray,
    title: str,
) -> plt.Figure:
    g = views_dict["global_view"]
    loc = views_dict["local_view"]
    odd = views_dict["odd_view"]
    even = views_dict["even_view"]
    sec = views_dict["secondary_view"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), dpi=130)

    # Panel 1: Global View + Grad-CAM
    pg = np.linspace(-0.5, 0.5, len(g))
    axes[0].imshow(
        global_cam[None, :],
        extent=[-0.5, 0.5, float(np.min(g)) - 0.15, float(np.max(g)) + 0.15],
        aspect="auto",
        cmap="YlOrRd",
        alpha=0.40,
        vmin=0.0,
        vmax=1.0,
    )
    axes[0].plot(pg, g, ".", ms=1.8, color="#1a252f")
    axes[0].set_title(f"{title} — Global View (2001 bins)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Orbital Phase")
    axes[0].set_ylabel("Normalized Flux")
    axes[0].grid(alpha=0.2)

    # Panel 2: Local View + Grad-CAM
    pl = np.linspace(-4.0, 4.0, len(loc))
    axes[1].imshow(
        local_cam[None, :],
        extent=[-4.0, 4.0, float(np.min(loc)) - 0.15, float(np.max(loc)) + 0.15],
        aspect="auto",
        cmap="YlOrRd",
        alpha=0.42,
        vmin=0.0,
        vmax=1.0,
    )
    axes[1].plot(pl, loc, "o-", ms=2.2, lw=1.1, color="#1a252f")
    axes[1].set_title("Local Primary Transit (±4 Durations) + Grad-CAM", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Time from Transit Center (Durations)")
    axes[1].grid(alpha=0.2)

    # Panel 3: Odd / Even / Secondary
    axes[2].plot(pl, odd, "-", lw=1.3, color="#2980b9", label="Odd Transits")
    axes[2].plot(pl, even, "--", lw=1.3, color="#e67e22", label="Even Transits")
    axes[2].plot(pl, sec, "-", lw=1.1, color="#c0392b", alpha=0.8, label="Secondary (Phase 0.5)")
    axes[2].set_title("Eclipsing Binary Check (Odd/Even & Secondary)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Offset (Durations)")
    axes[2].legend(fontsize=8, loc="lower right")
    axes[2].grid(alpha=0.2)

    fig.tight_layout()
    return fig


def main() -> None:
    st.title("🪐 Exoplanet Finder — 1D CNN for NASA Kepler Light Curves")
    st.caption(
        "PyTorch Multi-View 1D CNN separating genuine Exoplanet Candidates (PC) from Eclipsing Binaries (AFP) "
        "and instrumental artifacts (NTP) with 1D Grad-CAM interpretability."
    )

    data_cfg = load_data_cfg()

    with st.sidebar:
        st.header("Model Configuration")
        model_choice = st.selectbox(
            "Trained Ensemble Checkpoint",
            options=["AstroResNet-1D (Multi-View)", "AstroNet-1D (2018 Reproduction)"],
        )
        ckpt_dir = (
            ROOT / "artifacts/checkpoints/astroresnet"
            if "AstroResNet" in model_choice
            else ROOT / "artifacts/checkpoints/astronet"
        )
        ensemble = load_ensemble(str(ckpt_dir))
        if ensemble is None:
            st.warning(f"No trained checkpoints found in `{ckpt_dir}`. Run training first.")
        else:
            st.success(f"Loaded {len(ensemble.models)}-model ensemble (T={ensemble.temperature:.2f})")

        h5_path = ROOT / data_cfg["paths"]["multiview_h5"]
        if not h5_path.exists():
            h5_path = ROOT / data_cfg["paths"]["astronet_h5"]

    tab1, tab2, tab3 = st.tabs(
        [
            "🔬 Held-Out Test TCE Explorer",
            "🔭 Live NASA MAST & Kepler-90i Rediscovery",
            "📊 Benchmarks & Error Analysis",
        ]
    )

    with tab1:
        test_df = load_test_catalog(str(h5_path))
        if test_df is None or ensemble is None:
            st.info("Run the preprocessing and training scripts to inspect held-out Kepler test TCEs.")
        else:
            cls_filter = st.radio(
                "Filter NASA Autovetter Ground-Truth Class",
                ["All", "PC (Planet Candidate)", "AFP (Eclipsing Binary / Astro FP)", "NTP (Non-Transiting)"],
                horizontal=True,
            )
            filtered = test_df.copy()
            if cls_filter.startswith("PC"):
                filtered = filtered[filtered["av_training_set"] == "PC"]
            elif cls_filter.startswith("AFP"):
                filtered = filtered[filtered["av_training_set"] == "AFP"]
            elif cls_filter.startswith("NTP"):
                filtered = filtered[filtered["av_training_set"] == "NTP"]

            if len(filtered) == 0:
                st.warning("No test TCEs match this filter.")
            else:
                labels = [
                    f"TCE {r.tce_id} | KIC {r.kepid} | True={r.av_training_set} | P={r.period:.2f}d | SNR={r.snr:.1f}"
                    for r in filtered.itertuples(index=False)
                ]
                choice_idx = st.selectbox(
                    "Select Held-Out Kepler TCE", range(len(labels)), format_func=lambda i: labels[i]
                )
                sel = filtered.iloc[choice_idx]

                views_dict, pred, cams = score_and_explain_h5_row(
                    str(h5_path), str(ckpt_dir), int(sel["h5_idx"])
                )

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Predicted P(Planet)", f"{pred['probability']:.3f}", f"± {pred['std_member_prob']:.3f}")
                c2.metric("Model Verdict", "PLANET" if pred["probability"] >= 0.5 else "FALSE POSITIVE")
                c3.metric("NASA Ground Truth", sel["av_training_set"])
                c4.metric("Orbital Period", f"{sel['period']:.3f} d")

                fig = render_views_with_gradcam(views_dict, cams["global_cam"], cams["local_cam"], f"KIC {sel['kepid']}")
                st.pyplot(fig)
                plt.close(fig)

    with tab2:
        st.subheader("Live NASA MAST Kepler Photometry Fetch & Vetting")
        presets = {
            "Kepler-90i (KIC 11442793 — 8th planet, S/N 8.7)": (11442793, 14.44912, 2.2, 2.70408),
            "Kepler-10b (KIC 11904151 — First rocky exoplanet)": (11904151, 0.837495, 131.574858, 1.811),
            "Kepler-80g (KIC 4852528 — 5-planet resonant chain)": (4852528, 14.64558, 135.9301, 3.55),
            "Held-Out Eclipsing Binary (KIC 2973509)": (2973509, 6.62761, 132.547, 6.13),
            "Custom KIC Target": (11442793, 14.44912, 2.2, 2.70408),
        }
        preset_name = st.selectbox("Choose Showcase Target or Custom", list(presets.keys()))
        def_kic, def_p, def_t0, def_dur = presets[preset_name]

        col1, col2, col3, col4 = st.columns(4)
        kepid_in = col1.number_input("KIC ID", value=int(def_kic), step=1)
        period_in = col2.number_input("Period (days)", value=float(def_p), format="%.6f")
        t0_in = col3.number_input("Epoch t0 (BKJD)", value=float(def_t0), format="%.6f")
        dur_in = col4.number_input("Duration (hours)", value=float(def_dur), format="%.4f")

        if st.button("Fetch Live Kepler Light Curve & Predict", type="primary"):
            if ensemble is None:
                st.error("Load a trained ensemble checkpoint first.")
            else:
                cache_dir = ROOT / data_cfg["paths"]["fits_cache"]
                with st.spinner(f"Fetching Q0–Q17 PDCSAP_FLUX for KIC {kepid_in} from NASA STScI/MAST..."):
                    from exoplanet_finder.data.mast_stream import (
                        _cleanup_star_fits,
                        fetch_kepler_light_curve,
                    )
                    from exoplanet_finder.data.preprocessing import generate_views
                    from exoplanet_finder.evaluation.gradcam import compute_ensemble_gradcam

                    try:
                        t_vals, f_vals = fetch_kepler_light_curve(int(kepid_in), download_dir=cache_dir)
                        views = generate_views(t_vals, f_vals, period_in, t0_in, dur_in, detrend=True)
                        pred = ensemble.predict_views(
                            views.global_view,
                            views.local_view,
                            views.odd_view,
                            views.even_view,
                            views.secondary_view,
                        )
                        cams = compute_ensemble_gradcam(
                            ensemble,
                            views.global_view,
                            views.local_view,
                            views.odd_view,
                            views.even_view,
                            views.secondary_view,
                        )
                    finally:
                        _cleanup_star_fits(cache_dir, int(kepid_in))

                m1, m2, m3 = st.columns(3)
                m1.metric("Calibrated P(Planet)", f"{pred['probability']:.4f}", f"± {pred['std_member_prob']:.4f}")
                m2.metric("Classification", "🪐 PLANET CANDIDATE" if pred["probability"] >= 0.5 else "🚫 FALSE POSITIVE")
                m3.metric("Data Points Stitched", f"{len(t_vals):,}")

                views_dict = {
                    "global_view": views.global_view,
                    "local_view": views.local_view,
                    "odd_view": views.odd_view,
                    "even_view": views.even_view,
                    "secondary_view": views.secondary_view,
                }
                fig = render_views_with_gradcam(views_dict, cams["global_cam"], cams["local_cam"], f"Live KIC {kepid_in}")
                st.pyplot(fig)
                plt.close(fig)

    with tab3:
        comp_json = ROOT / "artifacts/evaluation/model_comparison.json"
        if not comp_json.exists():
            st.info("Run `python -m exoplanet_finder.evaluation.error_analysis` to populate model benchmarks.")
        else:
            report = json.loads(comp_json.read_text(encoding="utf-8"))
            rows = []
            for m_name, m_data in report["models"].items():
                tm = m_data["test_metrics"]
                ci = m_data["bootstrap_95_ci"]
                sl = m_data["slice_analysis"]["by_av_training_set"]
                rows.append(
                    {
                        "Model": m_name,
                        "PR-AUC": f"{tm['pr_auc']:.4f} [{ci['pr_auc']['ci_low']:.3f}, {ci['pr_auc']['ci_high']:.3f}]",
                        "ROC-AUC": f"{tm['roc_auc']:.4f} [{ci['roc_auc']['ci_low']:.3f}, {ci['roc_auc']['ci_high']:.3f}]",
                        "F1": f"{tm['f1']:.4f}",
                        "Brier": f"{tm['brier_score']:.4f}",
                        "AFP (EB) Rejection": f"{100.0 * sl.get('AFP', {}).get('rejection_rate', 0.0):.1f}%",
                        "NTP Rejection": f"{100.0 * sl.get('NTP', {}).get('rejection_rate', 0.0):.1f}%",
                        "PC Recovery": f"{100.0 * sl.get('PC', {}).get('recovery_rate', 0.0):.1f}%",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            curves_png = ROOT / "artifacts/evaluation/model_comparison_curves.png"
            if curves_png.exists():
                st.image(str(curves_png), caption="Test Set PR, ROC, and Probability Calibration Curves")

            hero_png = ROOT / "artifacts/rediscovery/kepler90i_vs_eclipsing_binary.png"
            if hero_png.exists():
                st.image(str(hero_png), caption="Out-of-Sample Live Rediscovery: Kepler-90i vs. Held-Out Eclipsing Binary")


if __name__ == "__main__":
    main()
