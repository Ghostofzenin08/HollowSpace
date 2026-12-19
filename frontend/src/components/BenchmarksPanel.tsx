"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { RefreshCw } from "lucide-react";
import PlotlyChart from "./PlotlyChart";
import { fetchBenchmarks } from "@/lib/api";

const COLORS: Record<string, string> = {
  dummy_stratified: "#64748b",
  logistic_regression_views: "#38bdf8",
  lightgbm_physics: "#34d399",
  astronet_1d: "#fb923c",
  astroresnet_1d: "#c084fc",
};

let cachedBenchmarks: { report: Record<string, any>; curves: Record<string, any> } | null = null;

export default function BenchmarksPanel() {
  const [data, setData] = useState<{ report: Record<string, any>; curves: Record<string, any> } | null>(
    () => cachedBenchmarks
  );
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(!cachedBenchmarks);

  const loadData = useCallback((force = false, signal?: AbortSignal) => {
    if (!force && cachedBenchmarks) {
      setData(cachedBenchmarks);
      setLoading(false);
      setError(null);
      return;
    }
    setLoading(true);
    setError(null);
    fetchBenchmarks(signal)
      .then((res) => {
        cachedBenchmarks = res;
        setData(res);
      })
      .catch((e) => {
        if (e?.name !== "AbortError") {
          setError(e.message || "Failed to load benchmarks.");
        }
      })
      .finally(() => {
        if (!signal?.aborted) setLoading(false);
      });
  }, []);

  useEffect(() => {
    const ac = new AbortController();
    loadData(false, ac.signal);
    return () => ac.abort();
  }, [loadData]);

  const models = data?.report?.models || {};
  const curves = data?.curves || {};

  const prTraces = useMemo(() => {
    if (!Object.keys(curves).length) return [];
    const list: any[] = Object.entries(curves).map(([name, c]: [string, any]) => ({
      type: "scatter",
      mode: "lines",
      name,
      x: c.pr_recall,
      y: c.pr_precision,
      line: { color: COLORS[name] || "#e2e8f0", width: name === "astroresnet_1d" ? 3 : 1.8 },
    }));
    list.push({
      type: "scatter",
      mode: "markers",
      name: "AstroNet 2018 Ref (0.95@0.90)",
      x: [0.95],
      y: [0.9],
      marker: { symbol: "star", size: 12, color: "#f43f5e" },
    });
    return list;
  }, [curves]);

  const rocTraces = useMemo(
    () =>
      Object.entries(curves).map(([name, c]: [string, any]) => ({
        type: "scatter",
        mode: "lines",
        name,
        x: c.roc_fpr,
        y: c.roc_tpr,
        line: { color: COLORS[name] || "#e2e8f0", width: name === "astroresnet_1d" ? 3 : 1.8 },
      })),
    [curves]
  );

  const calTraces = useMemo(() => {
    if (!Object.keys(curves).length) return [];
    const list: any[] = Object.entries(curves)
      .filter(([name, c]: [string, any]) => name !== "dummy_stratified" && c.cal_pred?.length)
      .map(([name, c]: [string, any]) => ({
        type: "scatter",
        mode: "lines+markers",
        name,
        x: c.cal_pred,
        y: c.cal_obs,
        line: { color: COLORS[name] || "#e2e8f0", width: 2 },
      }));
    list.push({
      type: "scatter",
      mode: "lines",
      name: "Perfect Calibration",
      x: [0, 1],
      y: [0, 1],
      line: { color: "#94a3b8", dash: "dash", width: 1.2 },
    });
    return list;
  }, [curves]);

  const prLayout = useMemo(
    () => ({
      margin: { l: 50, r: 16, t: 24, b: 92 },
      xaxis: { title: "Recall" },
      yaxis: { title: "Precision" },
      legend: { orientation: "h", y: -0.32, x: 0 },
    }),
    []
  );

  const rocLayout = useMemo(
    () => ({
      margin: { l: 50, r: 16, t: 24, b: 92 },
      xaxis: { title: "False Positive Rate" },
      yaxis: { title: "True Positive Rate" },
      legend: { orientation: "h", y: -0.32, x: 0 },
    }),
    []
  );

  const calLayout = useMemo(
    () => ({
      margin: { l: 50, r: 16, t: 24, b: 92 },
      xaxis: { title: "Predicted Probability" },
      yaxis: { title: "Observed Planet Fraction" },
      legend: { orientation: "h", y: -0.32, x: 0 },
    }),
    []
  );

  if (error) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-sm text-rose-200">
        <span>{error} (Render free-tier instances can take ~30s to wake from sleep.)</span>
        <button
          onClick={() => loadData(true)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-rose-500/25 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-500/40"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Retry
        </button>
      </div>
    );
  }
  if (loading || !data) {
    return (
      <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0d1424]/85 p-6">
        <div className="text-sm text-slate-400">Loading unified model benchmarks & 95% bootstrap CIs...</div>
        {[0, 1, 2, 3].map((r) => (
          <div key={r} className="h-9 w-full animate-pulse rounded-lg bg-slate-800/60" />
        ))}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="overflow-x-auto rounded-2xl border border-slate-800/80 bg-[#0d1424]/85">
        <div className="border-b border-slate-800 px-5 py-3.5">
          <h2 className="text-sm font-bold text-white">
            Zero-Leakage kepid-Grouped Holdout Leaderboard (Real NASA Kepler DR24)
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            827 leaked host stars removed vs. naive AstroNet row splits • 1,000-resample 95% bootstrap CIs
          </p>
        </div>
        <table className="w-full text-left text-xs">
          <thead className="bg-slate-950/60 text-[11px] uppercase tracking-wider text-slate-400">
            <tr>
              <th className="px-4 py-3">Model</th>
              <th className="px-4 py-3">PR-AUC (95% CI)</th>
              <th className="px-4 py-3">ROC-AUC (95% CI)</th>
              <th className="px-4 py-3">F1</th>
              <th className="px-4 py-3">Brier</th>
              <th className="px-4 py-3">PC Recovery</th>
              <th className="px-4 py-3">AFP (EB) Rej.</th>
              <th className="px-4 py-3">NTP Rej.</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 font-mono">
            {Object.entries(models).map(([name, m]: [string, any]) => {
              const tm = m.test_metrics;
              const ci = m.bootstrap_95_ci;
              const sl = m.slice_analysis.by_av_training_set;
              const highlight = name === "astroresnet_1d";
              return (
                <tr key={name} className={highlight ? "bg-purple-500/10" : ""}>
                  <td className={`px-4 py-3 font-semibold ${highlight ? "text-purple-200" : "text-slate-200"}`}>
                    {name}
                  </td>
                  <td className="px-4 py-3 text-emerald-300">
                    {tm.pr_auc.toFixed(4)} [{ci.pr_auc.ci_low.toFixed(3)}, {ci.pr_auc.ci_high.toFixed(3)}]
                  </td>
                  <td className="px-4 py-3 text-sky-300">
                    {tm.roc_auc.toFixed(4)} [{ci.roc_auc.ci_low.toFixed(3)}, {ci.roc_auc.ci_high.toFixed(3)}]
                  </td>
                  <td className="px-4 py-3 text-slate-200">{tm.f1.toFixed(4)}</td>
                  <td className="px-4 py-3 text-slate-300">{tm.brier_score.toFixed(4)}</td>
                  <td className="px-4 py-3 text-emerald-300">
                    {((sl.PC?.recovery_rate || 0) * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-3 text-amber-300">
                    {((sl.AFP?.rejection_rate || 0) * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-3 text-sky-300">
                    {((sl.NTP?.rejection_rate || 0) * 100).toFixed(1)}%
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-200">Precision-Recall Curve</h3>
          <PlotlyChart data={prTraces} layout={prLayout} height={340} />
        </div>
        <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-200">ROC Curve</h3>
          <PlotlyChart data={rocTraces} layout={rocLayout} height={340} />
        </div>
        <div className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
          <h3 className="mb-1 text-sm font-semibold text-slate-200">Probability Calibration</h3>
          <PlotlyChart data={calTraces} layout={calLayout} height={340} />
        </div>
      </div>
    </div>
  );
}
