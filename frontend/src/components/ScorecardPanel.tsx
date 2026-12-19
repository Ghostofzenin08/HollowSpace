"use client";

import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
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

  return (
    <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/90 p-5 shadow-xl backdrop-blur">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-xl font-bold tracking-tight text-white">{bundle.target_id}</h2>
            <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide text-sky-300">
              {bundle.mission}
            </span>
            {bundle.av_training_set && (
              <span className="rounded-full border border-purple-500/30 bg-purple-500/10 px-2.5 py-0.5 text-xs font-semibold text-purple-300">
                NASA Label: {bundle.av_training_set}
              </span>
            )}
            {bundle.prediction.engine && (
              <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-0.5 text-xs text-slate-300">
                <Cpu className="h-3 w-3 text-emerald-400" />
                {bundle.prediction.engine}
                {bundle.prediction.latency_ms ? ` • ${bundle.prediction.latency_ms} ms` : ""}
              </span>
            )}
          </div>
          <p className="mt-1 font-mono text-xs text-slate-400">
            P = {bundle.ephemeris.period.toFixed(5)} d &nbsp;|&nbsp; t0 ={" "}
            {bundle.ephemeris.t0.toFixed(4)} &nbsp;|&nbsp; Duration ={" "}
            {bundle.ephemeris.duration_hours.toFixed(2)} h
            {bundle.n_points ? `  |  ${bundle.n_points.toLocaleString()} cadences` : ""}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {onRunPixelDiag && (bundle.mission === "kepler" || bundle.mission === "tess") && (
            <button
              onClick={onRunPixelDiag}
              disabled={loadingPixel}
              className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3.5 py-2 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-500/25 disabled:opacity-50"
            >
              <ScanEye className="h-3.5 w-3.5" />
              {loadingPixel ? "Fetching TPF Pixels..." : "TPF Pixel Difference Image"}
            </button>
          )}
          <button
            onClick={onDownloadPdf}
            disabled={loadingPdf}
            className="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/40 bg-sky-500/15 px-3.5 py-2 text-xs font-semibold text-sky-200 transition hover:bg-sky-500/25 disabled:opacity-50"
          >
            <FileDown className="h-3.5 w-3.5" />
            {loadingPdf ? "Rendering PDF..." : "Download PDF Dossier"}
          </button>
        </div>
      </div>

      {/* Probability Gauge + Verdict */}
      <div className="mt-5 grid gap-4 md:grid-cols-12">
        <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-[#090f1d] p-4 md:col-span-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Calibrated P(Planet)
            </span>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${
                isPlanet
                  ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                  : "bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40"
              }`}
            >
              {isPlanet ? "PLANET CANDIDATE" : "FALSE POSITIVE"}
            </span>
          </div>

          <div className="mt-3 flex items-baseline gap-2">
            <span className="font-mono text-4xl font-extrabold text-white">{pct.toFixed(1)}%</span>
            <span className="font-mono text-sm text-slate-400">
              ± {(std * 100).toFixed(1)}% ({bundle.prediction.n_members}-model ensemble)
            </span>
          </div>

          <div className="mt-3">
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full rounded-full transition-all duration-500 ${
                  isPlanet
                    ? "bg-gradient-to-r from-sky-400 to-emerald-400"
                    : "bg-gradient-to-r from-rose-500 to-amber-400"
                }`}
                style={{ width: `${Math.min(100, Math.max(2, pct))}%` }}
              />
            </div>
            <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
              <span>0% False Positive</span>
              <span>50% Threshold</span>
              <span>100% Planet</span>
            </div>
          </div>
        </div>

        {/* Traffic-Light Physics Diagnostic Scorecard */}
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3 md:col-span-7">
          {bundle.scorecard.map((check) => {
            const styles =
              check.status === "pass"
                ? {
                    border: "border-emerald-500/25 bg-emerald-500/5",
                    icon: <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />,
                    val: "text-emerald-300",
                  }
                : check.status === "warn"
                  ? {
                      border: "border-amber-500/30 bg-amber-500/5",
                      icon: <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />,
                      val: "text-amber-300",
                    }
                  : check.status === "fail"
                    ? {
                        border: "border-rose-500/30 bg-rose-500/5",
                        icon: <XCircle className="h-4 w-4 shrink-0 text-rose-400" />,
                        val: "text-rose-300",
                      }
                    : {
                        border: "border-slate-800 bg-slate-900/50",
                        icon: <HelpCircle className="h-4 w-4 shrink-0 text-slate-500" />,
                        val: "text-slate-400",
                      };

            return (
              <div
                key={check.id}
                title={check.detail}
                className={`rounded-xl border p-3 transition hover:border-slate-600 ${styles.border}`}
              >
                <div className="flex items-start gap-2">
                  {styles.icon}
                  <div className="min-w-0">
                    <div className="truncate text-xs font-semibold text-slate-200">
                      {check.label}
                    </div>
                    <div className={`mt-0.5 font-mono text-xs font-bold ${styles.val}`}>
                      {check.value}
                    </div>
                    <p className="mt-1 line-clamp-2 text-[11px] leading-snug text-slate-400">
                      {check.detail}
                    </p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
