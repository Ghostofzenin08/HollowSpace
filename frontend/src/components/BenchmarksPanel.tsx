"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { RefreshCw } from "lucide-react";
import PlotlyChart from "./PlotlyChart";
import { fetchBenchmarks } from "@/lib/api";

const COLORS: Record<string, string> = {
  dummy_stratified: "#6B7280",
  logistic_regression_views: "#38BDF8",
  lightgbm_physics: "#34D399",
  astronet_1d: "#F59E0B",
  astroresnet_1d: "#E6EAF0",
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
      line: { color: COLORS[name] || "#E6EAF0", width: name === "astroresnet_1d" ? 2.6 : 1.6 },
    }));
    list.push({
      type: "scatter",
      mode: "markers",
      name: "AstroNet 2018 Ref (0.95@0.90)",
      x: [0.95],
      y: [0.9],
      marker: { symbol: "star", size: 11, color: "#F43F5E" },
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
        line: { color: COLORS[name] || "#E6EAF0", width: name === "astroresnet_1d" ? 2.6 : 1.6 },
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
        line: { color: COLORS[name] || "#E6EAF0", width: 1.8 },
      }));
    list.push({
      type: "scatter",
      mode: "lines",
      name: "Perfect Calibration",
      x: [0, 1],
      y: [0, 1],
      line: { color: "#6B7280", dash: "dash", width: 1.2 },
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
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-rose-500/35 bg-rose-500/10 p-5 text-xs text-rose-300">
        <span>{error} (Cold start may take ~30s.)</span>
        <button
          type="button"
          onClick={() => loadData(true)}
          className="inline-flex items-center gap-1.5 rounded border border-[#222730] bg-[#0B0D10] px-3 py-1 font-medium text-[#E6EAF0] hover:border-[#38BDF8]/60"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Retry
        </button>
      </div>
    );
  }
  if (loading || !data) {
    return (
      <div className="space-y-4 rounded-lg border border-[#222730] bg-[#13161C] p-5">
        <div className="font-mono text-xs text-[#9CA3AF]">
          Starting inference server (~30s on cold start)...
        </div>
        {[0, 1, 2, 3].map((r) => (
          <div key={r} className="h-9 w-full animate-pulse rounded bg-[#0B0D10]" />
        ))}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="overflow-x-auto rounded-lg border border-[#222730] bg-[#13161C]">
        <div className="border-b border-[#222730] px-5 py-3.5">
          <h2 className="text-sm font-semibold text-[#E6EAF0]">
            DR24 Holdout Benchmarks
          </h2>
          <p className="mt-0.5 font-mono tabular-nums text-xs text-[#6B7280]">
            kepid-grouped split (827 leaked host stars removed) · 1,000-resample 95% bootstrap CIs
          </p>
        </div>
        <table className="w-full text-left text-xs">
          <thead className="bg-[#0B0D10] text-[11px] uppercase tracking-wider text-[#6B7280]">
            <tr>
              <th className="px-4 py-2.5">Model</th>
              <th className="px-4 py-2.5">PR-AUC (95% CI)</th>
              <th className="px-4 py-2.5">ROC-AUC (95% CI)</th>
              <th className="px-4 py-2.5">F1</th>
              <th className="px-4 py-2.5">Brier</th>
              <th className="px-4 py-2.5">PC Rec.</th>
              <th className="px-4 py-2.5">AFP Rej.</th>
              <th className="px-4 py-2.5">NTP Rej.</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#222730] font-mono tabular-nums">
            {Object.entries(models).map(([name, m]: [string, any]) => {
              const tm = m.test_metrics;
              const ci = m.bootstrap_95_ci;
              const sl = m.slice_analysis.by_av_training_set;
              const highlight = name === "astroresnet_1d";
              return (
                <tr key={name} className={highlight ? "bg-[#181E27]" : ""}>
                  <td className={`px-4 py-2.5 font-semibold ${highlight ? "text-[#38BDF8]" : "text-[#E6EAF0]"}`}>
                    {name}
                  </td>
                  <td className="px-4 py-2.5 text-emerald-300">
                    {tm.pr_auc.toFixed(4)} [{ci.pr_auc.ci_low.toFixed(3)}, {ci.pr_auc.ci_high.toFixed(3)}]
                  </td>
                  <td className="px-4 py-2.5 text-[#38BDF8]">
                    {tm.roc_auc.toFixed(4)} [{ci.roc_auc.ci_low.toFixed(3)}, {ci.roc_auc.ci_high.toFixed(3)}]
                  </td>
                  <td className="px-4 py-2.5 text-[#E6EAF0]">{tm.f1.toFixed(4)}</td>
                  <td className="px-4 py-2.5 text-[#9CA3AF]">{tm.brier_score.toFixed(4)}</td>
                  <td className="px-4 py-2.5 text-emerald-300">
                    {((sl.PC?.recovery_rate || 0) * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-2.5 text-amber-300">
                    {((sl.AFP?.rejection_rate || 0) * 100).toFixed(1)}%
                  </td>
                  <td className="px-4 py-2.5 text-[#38BDF8]">
                    {((sl.NTP?.rejection_rate || 0) * 100).toFixed(1)}%
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-[#222730] bg-[#13161C] p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
            Precision-Recall
          </h3>
          <PlotlyChart data={prTraces} layout={prLayout} height={330} />
        </div>
        <div className="rounded-lg border border-[#222730] bg-[#13161C] p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
            ROC
          </h3>
          <PlotlyChart data={rocTraces} layout={rocLayout} height={330} />
        </div>
        <div className="rounded-lg border border-[#222730] bg-[#13161C] p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-[#9CA3AF]">
            Calibration
          </h3>
          <PlotlyChart data={calTraces} layout={calLayout} height={330} />
        </div>
      </div>
    </div>
  );
}
