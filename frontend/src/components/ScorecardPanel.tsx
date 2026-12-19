"use client";

import React, { useMemo } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileDown,
  HelpCircle,
  ScanEye,
  XCircle,
} from "lucide-react";
import type { AnalysisBundle } from "@/lib/api";

interface ScorecardPanelProps {
  bundle: AnalysisBundle;
  onDownloadPdf: () => void;
  onRunPixelDiag?: () => void;
  loadingPixel?: boolean;
  loadingPdf?: boolean;
}

function estimateMetricsFromBundle(bundle: AnalysisBundle): {
  depthPpm: number | null;
  snr: number | null;
} {
  let depthPpm: number | null =
    typeof bundle.ephemeris.depth_ppm === "number" && Number.isFinite(bundle.ephemeris.depth_ppm)
      ? bundle.ephemeris.depth_ppm
      : null;
  let snr: number | null =
    typeof bundle.ephemeris.snr === "number" && Number.isFinite(bundle.ephemeris.snr)
      ? bundle.ephemeris.snr
      : null;

  if ((depthPpm === null || snr === null) && bundle.candidates?.length) {
    const match = bundle.candidates.reduce((best, cur) =>
      Math.abs(cur.period - bundle.ephemeris.period) < Math.abs(best.period - bundle.ephemeris.period)
        ? cur
        : best
    );
    if (Math.abs(match.period - bundle.ephemeris.period) / Math.max(bundle.ephemeris.period, 1e-6) < 0.02) {
      if (depthPpm === null && Number.isFinite(match.depth_ppm)) depthPpm = match.depth_ppm;
      if (snr === null && Number.isFinite(match.snr)) snr = match.snr;
    }
  }

  if (
    (depthPpm === null || snr === null) &&
    bundle.timeline?.detrended_time?.length &&
    bundle.timeline?.detrended_flux?.length &&
    bundle.ephemeris.period > 0.05
  ) {
    const t = bundle.timeline.detrended_time;
    const f = bundle.timeline.detrended_flux;
    const p = bundle.ephemeris.period;
    const t0 = bundle.ephemeris.t0;
    const durDays = Math.max(1e-4, bundle.ephemeris.duration_hours / 24);
    const halfP = 0.5 * p;
    const inVals: number[] = [];
    const ootVals: number[] = [];

    for (let i = 0; i < t.length; i++) {
      const mod = (((t[i] - t0 + halfP) % p) + p) % p - halfP;
      const absPhase = Math.abs(mod);
      if (absPhase <= 0.5 * durDays) {
        inVals.push(f[i]);
      } else if (absPhase >= 0.75 * durDays) {
        ootVals.push(f[i]);
      }
    }

    if (inVals.length > 0 && ootVals.length >= 10) {
      const median = (arr: number[]) => {
        const s = [...arr].sort((a, b) => a - b);
        const mid = Math.floor(s.length / 2);
        return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
      };
      const ootMed = median(ootVals);
      const inMed = median(inVals);
      const depth = Math.max(0, ootMed - inMed);
      const absDev = ootVals.map((v) => Math.abs(v - ootMed));
      const sigma = Math.max(1e-8, 1.4826 * median(absDev));
      if (depthPpm === null) depthPpm = Math.round(depth * 1e6);
      if (snr === null) snr = (depth / sigma) * Math.sqrt(inVals.length);
    }
  }

  return { depthPpm, snr };
}

const CHECK_SHORT_LABELS: Record<string, string> = {
  transit_shape: "Transit Shape",
  odd_even: "Odd / Even",
  secondary_eclipse: "Secondary Eclipse",
  centroid_offset: "Centroid Shift",
  unfolded_consistency: "Multi-Transit",
  period_alias: "Period Alias",
};

export default function ScorecardPanel({
  bundle,
  onDownloadPdf,
  onRunPixelDiag,
  loadingPixel,
  loadingPdf,
}: ScorecardPanelProps) {
  const prob = bundle.prediction.probability;
  const std = bundle.prediction.std_member_prob;
  const isPlanet = prob >= 0.5;
  const pct = Math.round(prob * 1000) / 10;

  const { depthPpm, snr } = useMemo(() => estimateMetricsFromBundle(bundle), [bundle]);

  return (
    <section className="rounded-lg border border-[#222730] bg-[#13161C] p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
            Verdict &amp; Diagnostics
          </h2>
          {bundle.prediction.engine && (
            <span className="font-mono tabular-nums text-[11px] text-[#6B7280]">
              {bundle.prediction.engine}
              {bundle.prediction.latency_ms ? ` · ${bundle.prediction.latency_ms} ms` : ""}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {onRunPixelDiag && (bundle.mission === "kepler" || bundle.mission === "tess") && (
            <button
              type="button"
              onClick={onRunPixelDiag}
              disabled={loadingPixel}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#222730] bg-[#0B0D10] px-3 py-1.5 text-xs font-medium text-[#E6EAF0] transition hover:border-[#38BDF8]/60 disabled:opacity-50"
            >
              <ScanEye className="h-3.5 w-3.5 text-[#38BDF8]" />
              {loadingPixel ? "Loading TPF..." : "Pixel Difference"}
            </button>
          )}
          <button
            type="button"
            onClick={onDownloadPdf}
            disabled={loadingPdf}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#222730] bg-[#0B0D10] px-3 py-1.5 text-xs font-medium text-[#E6EAF0] transition hover:border-[#38BDF8]/60 disabled:opacity-50"
          >
            <FileDown className="h-3.5 w-3.5 text-[#38BDF8]" />
            {loadingPdf ? "Rendering..." : "Export PDF"}
          </button>
        </div>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-12">
        {/* Verdict & Numeric Readouts */}
        <div className="flex flex-col justify-between gap-4 rounded-md border border-[#222730] bg-[#0B0D10] p-4 lg:col-span-5">
          <div>
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs font-medium uppercase tracking-wider text-[#9CA3AF]">
                P(Planet)
              </span>
              <span
                className={`rounded border px-2 py-0.5 font-mono text-[11px] font-semibold ${
                  isPlanet
                    ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                    : "border-rose-500/35 bg-rose-500/10 text-rose-300"
                }`}
              >
                {isPlanet ? "PLANET CANDIDATE" : "FALSE POSITIVE"}
              </span>
            </div>

            <div className="mt-2.5 flex items-baseline gap-2.5">
              <span className="font-mono tabular-nums text-4xl font-bold tracking-tight text-[#E6EAF0]">
                {pct.toFixed(1)}%
              </span>
              <span className="font-mono tabular-nums text-xs text-[#9CA3AF]">
                ± {(std * 100).toFixed(1)}% · {bundle.prediction.n_members} models
              </span>
            </div>

            <div className="mt-3">
              <div className="h-1.5 w-full overflow-hidden rounded-sm bg-[#1C212A]">
                <div
                  className={`h-full transition-all duration-300 ${
                    isPlanet ? "bg-emerald-400" : "bg-rose-400"
                  }`}
                  style={{ width: `${Math.min(100, Math.max(2, pct))}%` }}
                />
              </div>
              <div className="mt-1 flex justify-between font-mono tabular-nums text-[10px] text-[#6B7280]">
                <span>0%</span>
                <span>50%</span>
                <span>100%</span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 border-t border-[#222730] pt-3 sm:grid-cols-4">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Period</div>
              <div className="mt-0.5 font-mono tabular-nums text-xs font-semibold text-[#E6EAF0]">
                {bundle.ephemeris.period.toFixed(5)} d
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Depth</div>
              <div className="mt-0.5 font-mono tabular-nums text-xs font-semibold text-[#E6EAF0]">
                {depthPpm !== null ? `${Math.round(depthPpm).toLocaleString()} ppm` : "—"}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">SNR</div>
              <div className="mt-0.5 font-mono tabular-nums text-xs font-semibold text-[#E6EAF0]">
                {snr !== null ? snr.toFixed(1) : "—"}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Duration</div>
              <div className="mt-0.5 font-mono tabular-nums text-xs font-semibold text-[#E6EAF0]">
                {bundle.ephemeris.duration_hours.toFixed(2)} h
              </div>
            </div>
          </div>
        </div>

        {/* Physics Diagnostic Scorecard */}
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:col-span-7">
          {bundle.scorecard.map((check) => {
            const styles =
              check.status === "pass"
                ? {
                    border: "border-[#222730] border-l-2 border-l-emerald-400",
                    icon: <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />,
                    val: "text-emerald-300",
                  }
                : check.status === "warn"
                  ? {
                      border: "border-[#222730] border-l-2 border-l-amber-400",
                      icon: <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />,
                      val: "text-amber-300",
                    }
                  : check.status === "fail"
                    ? {
                        border: "border-[#222730] border-l-2 border-l-rose-400",
                        icon: <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />,
                        val: "text-rose-300",
                      }
                    : {
                        border: "border-[#222730]",
                        icon: <HelpCircle className="h-3.5 w-3.5 shrink-0 text-[#6B7280]" />,
                        val: "text-[#9CA3AF]",
                      };

            const shortLabel = CHECK_SHORT_LABELS[check.id] ?? check.label;

            return (
              <div
                key={check.id}
                title={check.detail}
                className={`flex flex-col justify-between rounded-md border bg-[#0B0D10] p-3 ${styles.border}`}
              >
                <div className="flex items-center gap-1.5">
                  {styles.icon}
                  <span className="truncate text-xs font-medium text-[#9CA3AF]">
                    {shortLabel}
                  </span>
                </div>
                <div className={`mt-2 font-mono tabular-nums text-xs font-semibold ${styles.val}`}>
                  {check.value}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
