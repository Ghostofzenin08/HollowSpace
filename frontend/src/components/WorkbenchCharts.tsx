"use client";

import React, { useMemo, useState } from "react";
import { Flame, RefreshCw, Sparkles } from "lucide-react";
import PlotlyChart from "./PlotlyChart";
import type { AnalysisBundle, PixelDiagnostic } from "@/lib/api";

interface WorkbenchChartsProps {
  bundle: AnalysisBundle;
  pixelDiag: PixelDiagnostic | null;
  onRefold?: (period: number, t0: number, durationHours: number) => Promise<void>;
  refolding?: boolean;
}

export default function WorkbenchCharts({
  bundle,
  pixelDiag,
  onRefold,
  refolding,
}: WorkbenchChartsProps) {
  const [showGradCam, setShowGradCam] = useState(true);
  const [periodInput, setPeriodInput] = useState(bundle.ephemeris.period.toString());
  const [t0Input, setT0Input] = useState(bundle.ephemeris.t0.toString());
  const [durInput, setDurInput] = useState(bundle.ephemeris.duration_hours.toString());

  // Sync sliders/inputs when a new star bundle arrives
  React.useEffect(() => {
    setPeriodInput(bundle.ephemeris.period.toFixed(5));
    setT0Input(bundle.ephemeris.t0.toFixed(4));
    setDurInput(bundle.ephemeris.duration_hours.toFixed(3));
  }, [bundle.target_id, bundle.ephemeris.period, bundle.ephemeris.t0, bundle.ephemeris.duration_hours]);

  const phaseGlobal = useMemo(() => {
    const n = bundle.views.global_view.length;
    return Array.from({ length: n }, (_, i) => -0.5 + i / Math.max(n - 1, 1));
  }, [bundle.views.global_view.length]);

  const phaseLocal = useMemo(() => {
    const n = bundle.views.local_view.length;
    return Array.from({ length: n }, (_, i) => -4.0 + (8.0 * i) / Math.max(n - 1, 1));
  }, [bundle.views.local_view.length]);

  const globalTraces = useMemo(() => {
    const g = bundle.views.global_view;
    const minY = Math.min(...g) - 0.15;
    const maxY = Math.max(...g) + 0.15;
    const traces: any[] = [];
    if (showGradCam && bundle.gradcam.global_cam.length === g.length) {
      traces.push({
        type: "heatmap",
        x: phaseGlobal,
        y: [minY, maxY],
        z: [bundle.gradcam.global_cam, bundle.gradcam.global_cam],
        colorscale: [
          [0, "rgba(15, 23, 42, 0.0)"],
          [0.45, "rgba(251, 146, 60, 0.24)"],
          [1.0, "rgba(239, 68, 68, 0.52)"],
        ],
        showscale: false,
        hoverinfo: "skip",
      });
    }
    traces.push({
      type: "scattergl",
      mode: "markers",
      name: "Binned Global Flux",
      x: phaseGlobal,
      y: g,
      marker: { size: 3.2, color: "#38bdf8", opacity: 0.9 },
    });
    return traces;
  }, [bundle.views.global_view, bundle.gradcam.global_cam, phaseGlobal, showGradCam]);

  const localTraces = useMemo(() => {
    const loc = bundle.views.local_view;
    const minY = Math.min(...loc) - 0.15;
    const maxY = Math.max(...loc) + 0.15;
    const traces: any[] = [];
    if (showGradCam && bundle.gradcam.local_cam.length === loc.length) {
      traces.push({
        type: "heatmap",
        x: phaseLocal,
        y: [minY, maxY],
        z: [bundle.gradcam.local_cam, bundle.gradcam.local_cam],
        colorscale: [
          [0, "rgba(15, 23, 42, 0.0)"],
          [0.45, "rgba(251, 146, 60, 0.25)"],
          [1.0, "rgba(239, 68, 68, 0.55)"],
        ],
        showscale: false,
        hoverinfo: "skip",
      });
    }
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: "Local Primary Transit",
      x: phaseLocal,
      y: loc,
      line: { color: "#e2e8f0", width: 1.8 },
      marker: { size: 3.5, color: "#38bdf8" },
    });
    return traces;
  }, [bundle.views.local_view, bundle.gradcam.local_cam, phaseLocal, showGradCam]);

  const oddEvenTraces = useMemo(
    () => [
      {
        type: "scatter",
        mode: "lines",
        name: "Odd Transits",
        x: phaseLocal,
        y: bundle.views.odd_view,
        line: { color: "#38bdf8", width: 1.8 },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Even Transits",
        x: phaseLocal,
        y: bundle.views.even_view,
        line: { color: "#fb923c", width: 1.8, dash: "dash" },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Secondary (Phase 0.5)",
        x: phaseLocal,
        y: bundle.views.secondary_view,
        line: { color: "#f43f5e", width: 1.5 },
      },
    ],
    [bundle.views.odd_view, bundle.views.even_view, bundle.views.secondary_view, phaseLocal]
  );

  const handleManualRefold = () => {
    if (!onRefold) return;
    const p = parseFloat(periodInput);
    const t0 = parseFloat(t0Input);
    const d = parseFloat(durInput);
    if (Number.isFinite(p) && p > 0.05 && Number.isFinite(t0) && Number.isFinite(d) && d > 0.1) {
      onRefold(p, t0, d);
    }
  };

  return (
    <div className="space-y-4">
      {/* Multi-Planet Candidates & Interactive Refold Bar */}
      {(bundle.candidates?.length || bundle.cache_key) && (
        <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
            {bundle.candidates && bundle.candidates.length > 0 && (
              <div>
                <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-sky-300">
                  <Sparkles className="h-3.5 w-3.5" />
                  Blind Search Candidates (Iterative Multi-Planet Peeling)
                </div>
                <div className="flex flex-wrap gap-2">
                  {bundle.candidates.map((c) => {
                    const active = Math.abs(c.period - bundle.ephemeris.period) < 1e-3;
                    return (
                      <button
                        key={c.rank}
                        disabled={!onRefold || refolding}
                        onClick={() => onRefold?.(c.period, c.t0, c.duration_hours)}
                        className={`rounded-xl border px-3 py-1.5 text-left font-mono text-xs transition ${
                          active
                            ? "border-sky-400 bg-sky-500/20 text-white"
                            : "border-slate-700 bg-slate-900/70 text-slate-300 hover:border-sky-500/50"
                        }`}
                      >
                        <div className="font-bold">
                          #{c.rank} • P={c.period.toFixed(4)} d
                        </div>
                        <div className="text-[10px] text-slate-400">
                          SDE {c.sde.toFixed(1)} • {c.depth_ppm.toFixed(0)} ppm • {c.num_transits} tr
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {bundle.cache_key && onRefold && (
              <div className="flex flex-wrap items-end gap-2">
                <div>
                  <label className="block text-[10px] uppercase text-slate-400">Period (d)</label>
                  <input
                    type="number"
                    step="0.01"
                    value={periodInput}
                    onChange={(e) => setPeriodInput(e.target.value)}
                    className="w-28 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white focus:border-sky-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="block text-[10px] uppercase text-slate-400">Epoch t0</label>
                  <input
                    type="number"
                    step="0.05"
                    value={t0Input}
                    onChange={(e) => setT0Input(e.target.value)}
                    className="w-28 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white focus:border-sky-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="block text-[10px] uppercase text-slate-400">Duration (h)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={durInput}
                    onChange={(e) => setDurInput(e.target.value)}
                    className="w-24 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white focus:border-sky-500 focus:outline-none"
                  />
                </div>
                <button
                  onClick={handleManualRefold}
                  disabled={refolding}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${refolding ? "animate-spin" : ""}`} />
                  {refolding ? "Re-Folding..." : "Re-Fold & Score"}
                </button>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Global Folded View + Grad-CAM Toggle */}
      <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
        <div className="mb-2 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-200">
            Global Folded Orbit (2001 Bins) — Secondary Eclipse & Orbital Context
          </h3>
          <button
            onClick={() => setShowGradCam((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold transition ${
              showGradCam
                ? "border-orange-500/50 bg-orange-500/15 text-orange-300"
                : "border-slate-700 bg-slate-900 text-slate-400"
            }`}
          >
            <Flame className="h-3.5 w-3.5" />
            1D Grad-CAM {showGradCam ? "ON" : "OFF"}
          </button>
        </div>
        <PlotlyChart
          data={globalTraces}
          layout={{
            xaxis: { title: "Orbital Phase (Fraction of Period)", range: [-0.5, 0.5] },
            yaxis: { title: "Normalized Flux" },
            showlegend: false,
          }}
          height={290}
        />
      </div>

      {/* Local Transit + Odd/Even/Secondary */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-200">
            Local Primary Transit (±4 Durations) + 1D Grad-CAM
          </h3>
          <PlotlyChart
            data={localTraces}
            layout={{
              xaxis: { title: "Offset from Transit Center (Durations)" },
              yaxis: { title: "Normalized Flux" },
              showlegend: false,
            }}
            height={280}
          />
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-200">
            Eclipsing Binary Check (Odd vs. Even & Secondary Phase 0.5)
          </h3>
          <PlotlyChart
            data={oddEvenTraces}
            layout={{
              xaxis: { title: "Offset from Center (Durations)" },
              yaxis: { title: "Flux (Primary Scale)" },
              legend: { orientation: "h", y: 1.12, x: 0 },
            }}
            height={280}
          />
        </div>
      </div>

      {/* Interactive Timeline (WebGL) & Clickable BLS Periodogram */}
      {(bundle.timeline?.detrended_time?.length || bundle.periodogram?.periods?.length) && (
        <div className="grid gap-4 lg:grid-cols-2">
          {bundle.timeline && bundle.timeline.detrended_time.length > 0 && (
            <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
              <h3 className="mb-1 text-sm font-semibold text-slate-200">
                WebGL Detrended Light Curve Timeline (Zoom & Pan at 60 FPS)
              </h3>
              <PlotlyChart
                data={[
                  {
                    type: "scattergl",
                    mode: "markers",
                    name: "Detrended Flux",
                    x: bundle.timeline.detrended_time,
                    y: bundle.timeline.detrended_flux,
                    marker: { size: 2.6, color: "#34d399", opacity: 0.75 },
                  },
                ]}
                layout={{
                  xaxis: { title: "Time (BKJD / BTJD days)" },
                  yaxis: { title: "Relative Flux" },
                  showlegend: false,
                }}
                height={270}
              />
            </div>
          )}

          {bundle.periodogram && bundle.periodogram.periods.length > 0 && (
            <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
              <div className="mb-1 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-200">
                  BLS/TLS Periodogram — Click Any Peak to Re-Fold Live
                </h3>
                <span className="font-mono text-[10px] text-sky-300">interactive</span>
              </div>
              <PlotlyChart
                data={[
                  {
                    type: "scatter",
                    mode: "lines",
                    name: "Transit SNR Power",
                    x: bundle.periodogram.periods,
                    y: bundle.periodogram.powers,
                    line: { color: "#a855f7", width: 1.4 },
                    fill: "tozeroy",
                    fillcolor: "rgba(168, 85, 247, 0.14)",
                  },
                ]}
                layout={{
                  xaxis: { title: "Trial Orbital Period (days)", type: "log" },
                  yaxis: { title: "BLS Power (SNR)" },
                  showlegend: false,
                }}
                height={270}
                onPointClick={(clickedPeriod) => {
                  if (onRefold && clickedPeriod > 0.1) {
                    setPeriodInput(clickedPeriod.toFixed(5));
                    onRefold(clickedPeriod, bundle.ephemeris.t0, bundle.ephemeris.duration_hours);
                  }
                }}
              />
            </div>
          )}
        </div>
      )}

      {/* Auxiliary Diagnostics: Centroid Motion + Flux Trend + Optional TPF Difference Image */}
      {(bundle.diagnostics || pixelDiag) && (
        <div className="grid gap-4 lg:grid-cols-2">
          {bundle.diagnostics && (
            <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
              <h3 className="mb-1 text-sm font-semibold text-slate-200">
                {bundle.diagnostics.has_centroids
                  ? "Phase-Folded Centroid Offset (Background EB Check)"
                  : "Pre-Detrending Stellar Flux Trend (ExoMiner++ Channel)"}
              </h3>
              <PlotlyChart
                data={
                  bundle.diagnostics.has_centroids
                    ? [
                        {
                          type: "scatter",
                          mode: "lines",
                          name: "ΔCentroid X (σ)",
                          x: phaseLocal,
                          y: bundle.diagnostics.centroid_x,
                          line: { color: "#22d3ee", width: 1.5 },
                        },
                        {
                          type: "scatter",
                          mode: "lines",
                          name: "ΔCentroid Y (σ)",
                          x: phaseLocal,
                          y: bundle.diagnostics.centroid_y,
                          line: { color: "#f472b6", width: 1.5 },
                        },
                      ]
                    : [
                        {
                          type: "scatter",
                          mode: "lines",
                          name: "Baseline Stellar Trend",
                          x: bundle.diagnostics.flux_trend.map((_, i) => i),
                          y: bundle.diagnostics.flux_trend,
                          line: { color: "#fbbf24", width: 1.6 },
                        },
                      ]
                }
                layout={{
                  xaxis: {
                    title: bundle.diagnostics.has_centroids
                      ? "Offset from Transit Center (Durations)"
                      : "Normalized Baseline Bin",
                  },
                  yaxis: {
                    title: bundle.diagnostics.has_centroids ? "Shift (σ)" : "Normalized Trend (z)",
                  },
                  legend: { orientation: "h", y: 1.12, x: 0 },
                }}
                height={260}
              />
            </div>
          )}

          {pixelDiag && (
            <div className="rounded-2xl border border-indigo-500/30 bg-[#0d1424]/90 p-4">
              <div className="mb-1 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-indigo-200">
                  TPF In-Transit Difference Image ({pixelDiag.shape[0]}×{pixelDiag.shape[1]} px)
                </h3>
                <span className="font-mono text-[11px] text-indigo-300">
                  Offset: {pixelDiag.peak_offset_pixels} px
                </span>
              </div>
              <p className="mb-2 text-xs text-slate-400">{pixelDiag.verdict}</p>
              <PlotlyChart
                data={[
                  {
                    type: "heatmap",
                    z: pixelDiag.diff_image,
                    colorscale: "Inferno",
                    colorbar: { title: "ΔFlux" },
                  },
                ]}
                layout={{
                  xaxis: { title: "Detector Column (px)" },
                  yaxis: { title: "Detector Row (px)", scaleanchor: "x" },
                }}
                height={250}
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
