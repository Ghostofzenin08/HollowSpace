"use client";

import React, { useCallback, useMemo, useState } from "react";
import { Flame, RefreshCw, SlidersHorizontal } from "lucide-react";
import PlotlyChart from "./PlotlyChart";
import type { AnalysisBundle, PixelDiagnostic } from "@/lib/api";

interface PrimaryPlotsProps {
  bundle: AnalysisBundle;
  onRefold?: (period: number, t0: number, durationHours: number, optimizeT0?: boolean) => Promise<void>;
  refolding?: boolean;
}

export function PrimaryPlots({ bundle, onRefold, refolding }: PrimaryPlotsProps) {
  const [showGradCam, setShowGradCam] = useState(true);
  const [showRefold, setShowRefold] = useState(false);
  const [periodInput, setPeriodInput] = useState(bundle.ephemeris.period.toString());
  const [t0Input, setT0Input] = useState(bundle.ephemeris.t0.toString());
  const [durInput, setDurInput] = useState(bundle.ephemeris.duration_hours.toString());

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

  const timelineTraces = useMemo(() => {
    if (!bundle.timeline?.detrended_time?.length) return [];
    return [
      {
        type: "scattergl",
        mode: "markers",
        name: "Detrended Flux",
        x: bundle.timeline.detrended_time,
        y: bundle.timeline.detrended_flux,
        marker: { size: 2.5, color: "#38BDF8", opacity: 0.72 },
      },
    ];
  }, [bundle.timeline]);

  const timelineLayout = useMemo(
    () => ({
      xaxis: { title: "Time (BKJD / BTJD d)" },
      yaxis: { title: "Relative Flux" },
      showlegend: false,
    }),
    []
  );

  const periodogramTraces = useMemo(() => {
    if (!bundle.periodogram?.periods?.length) return [];
    return [
      {
        type: "scatter",
        mode: "lines",
        name: "Power",
        x: bundle.periodogram.periods,
        y: bundle.periodogram.powers,
        line: { color: "#38BDF8", width: 1.4 },
        fill: "tozeroy",
        fillcolor: "rgba(56, 189, 248, 0.10)",
      },
    ];
  }, [bundle.periodogram]);

  const periodogramLayout = useMemo(
    () => ({
      xaxis: { title: "Trial Period (d)", type: "log" },
      yaxis: { title: "Power (SNR)" },
      showlegend: false,
      shapes:
        bundle.ephemeris.period > 0
          ? [
              {
                type: "line",
                x0: bundle.ephemeris.period,
                x1: bundle.ephemeris.period,
                y0: 0,
                y1: 1,
                yref: "paper",
                line: { color: "#F59E0B", width: 1.5, dash: "dot" },
              },
            ]
          : [],
    }),
    [bundle.ephemeris.period]
  );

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
          [0, "rgba(11, 13, 16, 0.0)"],
          [0.45, "rgba(251, 146, 60, 0.22)"],
          [1.0, "rgba(239, 68, 68, 0.48)"],
        ],
        showscale: false,
        hoverinfo: "skip",
      });
    }
    traces.push({
      type: "scattergl",
      mode: "markers",
      name: "Global Flux",
      x: phaseGlobal,
      y: g,
      marker: { size: 3.0, color: "#38BDF8", opacity: 0.9 },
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
          [0, "rgba(11, 13, 16, 0.0)"],
          [0.45, "rgba(251, 146, 60, 0.24)"],
          [1.0, "rgba(239, 68, 68, 0.50)"],
        ],
        showscale: false,
        hoverinfo: "skip",
      });
    }
    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: "Local Transit",
      x: phaseLocal,
      y: loc,
      line: { color: "#E6EAF0", width: 1.6 },
      marker: { size: 3.2, color: "#38BDF8" },
    });
    return traces;
  }, [bundle.views.local_view, bundle.gradcam.local_cam, phaseLocal, showGradCam]);

  const globalLayout = useMemo(
    () => ({
      xaxis: { title: "Orbital Phase", range: [-0.5, 0.5] },
      yaxis: { title: "Normalized Flux" },
      showlegend: false,
    }),
    []
  );

  const localLayout = useMemo(
    () => ({
      xaxis: { title: "Transit Offset (Durations)" },
      yaxis: { title: "Normalized Flux" },
      showlegend: false,
    }),
    []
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

  const handlePeriodogramClick = useCallback(
    (clickedPeriod: number) => {
      if (onRefold && clickedPeriod > 0.1) {
        setPeriodInput(clickedPeriod.toFixed(5));
        onRefold(clickedPeriod, bundle.ephemeris.t0, bundle.ephemeris.duration_hours, true);
      }
    },
    [onRefold, bundle.ephemeris.t0, bundle.ephemeris.duration_hours]
  );

  const hasTimeline = timelineTraces.length > 0;
  const hasPeriodogram = periodogramTraces.length > 0;

  return (
    <section className="space-y-4">
      {/* Compact Target & Plot Toolbar */}
      <div className="rounded-lg border border-[#222730] bg-[#13161C] px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold tracking-tight text-[#E6EAF0]">
              {bundle.target_id}
            </h2>
            <span className="rounded border border-[#222730] bg-[#0B0D10] px-2 py-0.5 font-mono text-[11px] uppercase text-[#9CA3AF]">
              {bundle.mission}
            </span>
            {bundle.av_training_set && (
              <span className="rounded border border-[#222730] bg-[#0B0D10] px-2 py-0.5 font-mono text-[11px] text-[#9CA3AF]">
                {bundle.av_training_set}
              </span>
            )}
            {bundle.n_points ? (
              <span className="font-mono tabular-nums text-xs text-[#6B7280]">
                {bundle.n_points.toLocaleString()} cadences
              </span>
            ) : null}
            <span className="rounded border border-[#222730] bg-[#0B0D10] px-2 py-0.5 font-mono tabular-nums text-[11px] text-[#E6EAF0]">
              P={bundle.ephemeris.period.toFixed(4)} d
            </span>
            <span
              className={`rounded border px-2 py-0.5 font-mono tabular-nums text-[11px] font-medium ${
                bundle.prediction.probability >= 0.5
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                  : "border-rose-500/40 bg-rose-500/10 text-rose-300"
              }`}
            >
              P(Planet) {(bundle.prediction.probability * 100).toFixed(1)}%
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowGradCam((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                showGradCam
                  ? "border-orange-500/40 bg-orange-500/10 text-orange-300"
                  : "border-[#222730] bg-[#0B0D10] text-[#9CA3AF] hover:text-[#E6EAF0]"
              }`}
            >
              <Flame className="h-3.5 w-3.5" />
              Grad-CAM
            </button>

            {onRefold && (
              <button
                type="button"
                onClick={() => setShowRefold((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                  showRefold
                    ? "border-[#38BDF8]/50 bg-[#0B0D10] text-[#E6EAF0]"
                    : "border-[#222730] bg-[#0B0D10] text-[#9CA3AF] hover:text-[#E6EAF0]"
                }`}
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                Re-fold
              </button>
            )}
          </div>
        </div>

        {/* Multi-Planet Candidate Chips (if present) */}
        {bundle.candidates && bundle.candidates.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-[#222730] pt-3">
            <span className="text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
              Candidates
            </span>
            {bundle.candidates.map((c) => {
              const active = Math.abs(c.period - bundle.ephemeris.period) < 1e-3;
              return (
                <button
                  type="button"
                  key={c.rank}
                  disabled={!onRefold || refolding}
                  onClick={() => onRefold?.(c.period, c.t0, c.duration_hours)}
                  className={`rounded-md border px-2.5 py-1 text-left font-mono tabular-nums text-xs transition ${
                    active
                      ? "border-[#38BDF8] bg-[#18202B] text-[#E6EAF0]"
                      : "border-[#222730] bg-[#0B0D10] text-[#9CA3AF] hover:border-[#38BDF8]/50 hover:text-[#E6EAF0]"
                  }`}
                >
                  #{c.rank} · P={c.period.toFixed(4)} d · {c.depth_ppm.toFixed(0)} ppm · SNR{" "}
                  {c.snr.toFixed(1)}
                </button>
              );
            })}
          </div>
        )}

        {/* Collapsible Re-Fold Bar */}
        {showRefold && onRefold && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (!refolding) handleManualRefold();
            }}
            className="mt-3 flex flex-wrap items-end gap-3 border-t border-[#222730] pt-3"
          >
            <div>
              <label className="block text-[10px] uppercase tracking-wider text-[#6B7280]">
                Period (d)
              </label>
              <input
                type="number"
                step="0.0001"
                value={periodInput}
                onChange={(e) => setPeriodInput(e.target.value)}
                className="mt-1 w-28 rounded border border-[#222730] bg-[#0B0D10] px-2.5 py-1 font-mono tabular-nums text-xs text-[#E6EAF0] focus:border-[#38BDF8] focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-[10px] uppercase tracking-wider text-[#6B7280]">
                Epoch t0
              </label>
              <input
                type="number"
                step="0.01"
                value={t0Input}
                onChange={(e) => setT0Input(e.target.value)}
                className="mt-1 w-28 rounded border border-[#222730] bg-[#0B0D10] px-2.5 py-1 font-mono tabular-nums text-xs text-[#E6EAF0] focus:border-[#38BDF8] focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-[10px] uppercase tracking-wider text-[#6B7280]">
                Duration (h)
              </label>
              <input
                type="number"
                step="0.05"
                value={durInput}
                onChange={(e) => setDurInput(e.target.value)}
                className="mt-1 w-24 rounded border border-[#222730] bg-[#0B0D10] px-2.5 py-1 font-mono tabular-nums text-xs text-[#E6EAF0] focus:border-[#38BDF8] focus:outline-none"
              />
            </div>
            <button
              type="submit"
              disabled={refolding}
              className="inline-flex items-center gap-1.5 rounded bg-[#38BDF8] px-3 py-1.5 text-xs font-semibold text-[#0B0D10] transition hover:bg-[#60CAFA] disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${refolding ? "animate-spin" : ""}`} />
              {refolding ? "Re-folding..." : "Apply & Score"}
            </button>
          </form>
        )}
      </div>

      {/* Live Detrended Light Curve + Periodogram (when available) */}
      {(hasTimeline || hasPeriodogram) && (
        <div
          className={`grid gap-4 ${
            hasTimeline && hasPeriodogram ? "md:grid-cols-12" : "grid-cols-1"
          }`}
        >
          {hasTimeline && (
            <div
              className={`rounded-lg border border-[#222730] bg-[#13161C] p-4 ${
                hasPeriodogram ? "md:col-span-7" : ""
              }`}
            >
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
                  Light Curve
                </h3>
                <span className="font-mono tabular-nums text-[11px] text-[#6B7280]">
                  {bundle.timeline?.detrended_time.length.toLocaleString()} pts
                </span>
              </div>
              <PlotlyChart data={timelineTraces} layout={timelineLayout} height={240} />
            </div>
          )}

          {hasPeriodogram && (
            <div
              className={`rounded-lg border border-[#222730] bg-[#13161C] p-4 ${
                hasTimeline ? "md:col-span-5" : ""
              }`}
            >
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
                  Periodogram (
                  {(bundle.search_method === "interactive_refold"
                    ? "bls"
                    : bundle.search_method || "bls"
                  ).toUpperCase()}
                  )
                </h3>
                <span className="font-mono text-[11px] text-[#6B7280]">
                  Click peak to refold
                </span>
              </div>
              <PlotlyChart
                data={periodogramTraces}
                layout={periodogramLayout}
                height={240}
                onPointClick={handlePeriodogramClick}
              />
            </div>
          )}
        </div>
      )}

      {/* Folded Transit Plots (Global + Local) */}
      <div className="grid gap-4 md:grid-cols-12">
        <div className="rounded-lg border border-[#222730] bg-[#13161C] p-4 md:col-span-7">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
            Folded Orbit
          </h3>
          <PlotlyChart data={globalTraces} layout={globalLayout} height={245} />
        </div>

        <div className="rounded-lg border border-[#222730] bg-[#13161C] p-4 md:col-span-5">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
            Folded Transit
          </h3>
          <PlotlyChart data={localTraces} layout={localLayout} height={245} />
        </div>
      </div>
    </section>
  );
}

interface DiagnosticPlotsProps {
  bundle: AnalysisBundle;
  pixelDiag: PixelDiagnostic | null;
}

export function DiagnosticPlots({ bundle, pixelDiag }: DiagnosticPlotsProps) {
  const phaseLocal = useMemo(() => {
    const n = bundle.views.local_view.length;
    return Array.from({ length: n }, (_, i) => -4.0 + (8.0 * i) / Math.max(n - 1, 1));
  }, [bundle.views.local_view.length]);

  const oddEvenTraces = useMemo(
    () => [
      {
        type: "scatter",
        mode: "lines",
        name: "Odd",
        x: phaseLocal,
        y: bundle.views.odd_view,
        line: { color: "#38BDF8", width: 1.6 },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Even",
        x: phaseLocal,
        y: bundle.views.even_view,
        line: { color: "#F59E0B", width: 1.6, dash: "dash" },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Secondary (0.5)",
        x: phaseLocal,
        y: bundle.views.secondary_view,
        line: { color: "#F43F5E", width: 1.4 },
      },
    ],
    [bundle.views.odd_view, bundle.views.even_view, bundle.views.secondary_view, phaseLocal]
  );

  const oddEvenLayout = useMemo(
    () => ({
      xaxis: { title: "Transit Offset (Durations)" },
      yaxis: { title: "Normalized Flux" },
      legend: { orientation: "h", y: 1.14, x: 0 },
    }),
    []
  );

  const diagnosticsTraces = useMemo(() => {
    if (!bundle.diagnostics) return [];
    if (bundle.diagnostics.has_centroids) {
      return [
        {
          type: "scatter",
          mode: "lines",
          name: "ΔX (σ)",
          x: phaseLocal,
          y: bundle.diagnostics.centroid_x,
          line: { color: "#38BDF8", width: 1.5 },
        },
        {
          type: "scatter",
          mode: "lines",
          name: "ΔY (σ)",
          x: phaseLocal,
          y: bundle.diagnostics.centroid_y,
          line: { color: "#F59E0B", width: 1.5 },
        },
      ];
    }
    return [
      {
        type: "scatter",
        mode: "lines",
        name: "Flux Trend",
        x: bundle.diagnostics.flux_trend.map((_, i) => i),
        y: bundle.diagnostics.flux_trend,
        line: { color: "#F59E0B", width: 1.5 },
      },
    ];
  }, [bundle.diagnostics, phaseLocal]);

  const diagnosticsLayout = useMemo(
    () => ({
      xaxis: {
        title: bundle.diagnostics?.has_centroids ? "Transit Offset (Durations)" : "Baseline Bin",
      },
      yaxis: {
        title: bundle.diagnostics?.has_centroids ? "Shift (σ)" : "Normalized Trend (z)",
      },
      legend: { orientation: "h", y: 1.14, x: 0 },
    }),
    [bundle.diagnostics?.has_centroids]
  );

  const pixelTraces = useMemo(() => {
    if (!pixelDiag) return [];
    return [
      {
        type: "heatmap",
        z: pixelDiag.diff_image,
        colorscale: "Inferno",
        colorbar: { title: "ΔFlux" },
      },
    ];
  }, [pixelDiag]);

  const pixelLayout = useMemo(
    () => ({
      xaxis: { title: "Column (px)" },
      yaxis: { title: "Row (px)", scaleanchor: "x" },
    }),
    []
  );

  const hasSecondaryCol = Boolean(bundle.diagnostics || pixelDiag);

  return (
    <div className={`grid gap-4 ${hasSecondaryCol ? "lg:grid-cols-2" : "grid-cols-1"}`}>
      <div className="rounded-lg border border-[#222730] bg-[#13161C] p-4">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
          Odd / Even &amp; Secondary Eclipse
        </h3>
        <PlotlyChart data={oddEvenTraces} layout={oddEvenLayout} height={250} />
      </div>

      {bundle.diagnostics && (
        <div className="rounded-lg border border-[#222730] bg-[#13161C] p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
            {bundle.diagnostics.has_centroids
              ? "In-Transit Centroid Offset"
              : "Baseline Flux Trend"}
          </h3>
          <PlotlyChart data={diagnosticsTraces} layout={diagnosticsLayout} height={250} />
        </div>
      )}

      {pixelDiag && (
        <div className="rounded-lg border border-[#222730] bg-[#13161C] p-4 lg:col-span-2">
          <div className="mb-1 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
              TPF Difference Image ({pixelDiag.shape[0]}×{pixelDiag.shape[1]} px)
            </h3>
            <span className="font-mono tabular-nums text-xs text-[#E6EAF0]">
              Offset: {pixelDiag.peak_offset_pixels} px
            </span>
          </div>
          <p className="mb-2 text-xs text-[#9CA3AF]">{pixelDiag.verdict}</p>
          <PlotlyChart data={pixelTraces} layout={pixelLayout} height={250} />
        </div>
      )}
    </div>
  );
}
