"""MVP 9: Zero-dependency vector PDF Vetting Dossier generator using matplotlib PdfPages."""

from __future__ import annotations

import io
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

matplotlib.use("Agg")


def generate_vetting_dossier_pdf(
    target_id: str,
    mission: str,
    ephemeris: dict[str, float],
    prediction: dict[str, Any],
    views: dict[str, list[float] | np.ndarray],
    gradcam: dict[str, list[float] | np.ndarray],
    scorecard: list[dict[str, Any]],
) -> bytes:
    """Render a publication-grade 1-page PDF Exoplanet Vetting Dossier."""
    buf = io.BytesIO()
    prob = float(prediction.get("probability", 0.0))
    std = float(prediction.get("std_member_prob", 0.0))
    verdict = "PLANET CANDIDATE" if prob >= 0.5 else "FALSE POSITIVE"
    verdict_color = "#16a34a" if prob >= 0.5 else "#dc2626"

    g = np.asarray(views["global_view"], dtype=np.float32)
    loc = np.asarray(views["local_view"], dtype=np.float32)
    odd = np.asarray(views.get("odd_view", loc), dtype=np.float32)
    even = np.asarray(views.get("even_view", loc), dtype=np.float32)
    sec = np.asarray(views.get("secondary_view", np.zeros_like(loc)), dtype=np.float32)
    g_cam = np.asarray(gradcam.get("global_cam", np.zeros_like(g)), dtype=np.float32)
    l_cam = np.asarray(gradcam.get("local_cam", np.zeros_like(loc)), dtype=np.float32)

    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(11.0, 8.5), dpi=150)
        gs = fig.add_gridspec(3, 2, height_ratios=[0.75, 1.15, 1.15], hspace=0.42, wspace=0.25)

        # Header & Scorecard Summary
        ax_hdr = fig.add_subplot(gs[0, :])
        ax_hdr.axis("off")
        ax_hdr.text(
            0.0,
            0.88,
            f"HollowSpace v2 — Exoplanet Vetting Dossier: {target_id} ({mission.upper()})",
            fontsize=14,
            fontweight="bold",
            color="#0f172a",
        )
        ax_hdr.text(
            0.0,
            0.55,
            f"Verdict: {verdict}   |   Calibrated P(Planet) = {prob:.3f} ± {std:.3f}   |   "
            f"P = {ephemeris.get('period', 0):.5f} d   |   t0 = {ephemeris.get('t0', 0):.3f}   |   "
            f"Duration = {ephemeris.get('duration_hours', 0):.2f} h",
            fontsize=10,
            fontweight="bold",
            color=verdict_color,
        )
        card_lines = "   •   ".join(
            f"[{c['status'].upper()}] {c['label']}: {c['value']}" for c in scorecard[:6]
        )
        ax_hdr.text(0.0, 0.14, card_lines, fontsize=7.6, color="#334155", wrap=True)

        # Row 2: Global View + 1D Grad-CAM
        ax_g = fig.add_subplot(gs[1, :])
        pg = np.linspace(-0.5, 0.5, len(g))
        ax_g.imshow(
            g_cam[None, :],
            extent=[-0.5, 0.5, float(np.min(g)) - 0.15, float(np.max(g)) + 0.15],
            aspect="auto",
            cmap="YlOrRd",
            alpha=0.38,
            vmin=0.0,
            vmax=1.0,
        )
        ax_g.plot(pg, g, ".", ms=2.0, color="#0f172a")
        ax_g.axvline(0.0, color="#2563eb", ls="--", lw=1.0, alpha=0.6)
        ax_g.set_title("Global Folded Light Curve (2001 bins) + Global 1D Grad-CAM", fontsize=10, fontweight="bold")
        ax_g.set_xlabel("Orbital Phase")
        ax_g.set_ylabel("Normalized Flux")
        ax_g.grid(alpha=0.2)

        # Row 3 Left: Local View + 1D Grad-CAM
        ax_l = fig.add_subplot(gs[2, 0])
        pl = np.linspace(-4.0, 4.0, len(loc))
        ax_l.imshow(
            l_cam[None, :],
            extent=[-4.0, 4.0, float(np.min(loc)) - 0.15, float(np.max(loc)) + 0.15],
            aspect="auto",
            cmap="YlOrRd",
            alpha=0.40,
            vmin=0.0,
            vmax=1.0,
        )
        ax_l.plot(pl, loc, "o-", ms=2.0, lw=1.1, color="#0f172a")
        ax_l.set_title("Local Transit (±4 Durations) + Local 1D Grad-CAM", fontsize=9.5, fontweight="bold")
        ax_l.set_xlabel("Time from Transit Center (Durations)")
        ax_l.set_ylabel("Normalized Flux")
        ax_l.grid(alpha=0.2)

        # Row 3 Right: Odd/Even + Secondary Eclipse
        ax_oe = fig.add_subplot(gs[2, 1])
        ax_oe.plot(pl, odd, "-", lw=1.3, color="#2563eb", label="Odd Transits")
        ax_oe.plot(pl, even, "--", lw=1.3, color="#ea580c", label="Even Transits")
        ax_oe.plot(pl, sec, "-", lw=1.1, color="#dc2626", alpha=0.75, label="Secondary (Phase 0.5)")
        ax_oe.set_title("Eclipsing Binary Check (Odd/Even & Secondary)", fontsize=9.5, fontweight="bold")
        ax_oe.set_xlabel("Offset (Durations)")
        ax_oe.legend(loc="lower right", fontsize=8)
        ax_oe.grid(alpha=0.2)

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    return buf.getvalue()
