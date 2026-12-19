"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Compass, Database, Play, RefreshCw } from "lucide-react";
import {
  fetchTestCatalog,
  fetchUnkLeaderboard,
  inspectTestTce,
  type AnalysisBundle,
  type TestCatalogItem,
  type UnkCandidateItem,
} from "@/lib/api";

interface ExplorePanelProps {
  onSelectTestBundle: (bundle: AnalysisBundle) => void;
  onLiveVetUnk: (item: UnkCandidateItem) => void;
  subTab?: "test" | "unk";
  onSubTabChange?: (tab: "test" | "unk") => void;
  clsFilter?: string;
  onClsFilterChange?: (cls: string) => void;
}

const cachedTestCatalog = new Map<string, TestCatalogItem[]>();
let cachedUnkData: { items: UnkCandidateItem[]; total: number } | null = null;

export default function ExplorePanel({
  onSelectTestBundle,
  onLiveVetUnk,
  subTab: controlledSubTab,
  onSubTabChange,
  clsFilter: controlledClsFilter,
  onClsFilterChange,
}: ExplorePanelProps) {
  const [localSubTab, setLocalSubTab] = useState<"test" | "unk">("test");
  const [localClsFilter, setLocalClsFilter] = useState<string>("ALL");
  const subTab = controlledSubTab ?? localSubTab;
  const clsFilter = controlledClsFilter ?? localClsFilter;

  const setSubTab = (t: "test" | "unk") => {
    setLocalSubTab(t);
    onSubTabChange?.(t);
  };
  const setClsFilter = (c: string) => {
    setLocalClsFilter(c);
    onClsFilterChange?.(c);
  };

  const [testItems, setTestItems] = useState<TestCatalogItem[]>(
    () => cachedTestCatalog.get(clsFilter) ?? []
  );
  const [unkItems, setUnkItems] = useState<UnkCandidateItem[]>(
    () => cachedUnkData?.items ?? []
  );
  const [unkTotal, setUnkTotal] = useState<number>(() => cachedUnkData?.total ?? 4630);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadingIdx, setLoadingIdx] = useState<number | null>(null);

  const loadCurrentTab = useCallback(
    (forceRefresh = false, signal?: AbortSignal) => {
      if (subTab === "test") {
        const hit = !forceRefresh ? cachedTestCatalog.get(clsFilter) : undefined;
        if (hit) {
          setTestItems(hit);
          setError(null);
          setLoading(false);
          return;
        }
        setLoading(true);
        setError(null);
        fetchTestCatalog(clsFilter, signal)
          .then((items) => {
            cachedTestCatalog.set(clsFilter, items);
            setTestItems(items);
          })
          .catch((err) => {
            if (err?.name !== "AbortError") {
              setError(err?.message || "Failed to load held-out test catalog.");
            }
          })
          .finally(() => {
            if (!signal?.aborted) setLoading(false);
          });
      } else {
        if (!forceRefresh && cachedUnkData) {
          setUnkItems(cachedUnkData.items);
          setUnkTotal(cachedUnkData.total);
          setError(null);
          setLoading(false);
          return;
        }
        setLoading(true);
        setError(null);
        fetchUnkLeaderboard(12, 35, signal)
          .then((res) => {
            cachedUnkData = { items: res.items, total: res.total_unk_catalog };
            setUnkItems(res.items);
            setUnkTotal(res.total_unk_catalog);
          })
          .catch((err) => {
            if (err?.name !== "AbortError") {
              setError(err?.message || "Failed to load unlabeled DR24 UNK catalog.");
            }
          })
          .finally(() => {
            if (!signal?.aborted) setLoading(false);
          });
      }
    },
    [subTab, clsFilter]
  );

  useEffect(() => {
    const ac = new AbortController();
    loadCurrentTab(false, ac.signal);
    return () => ac.abort();
  }, [loadCurrentTab]);

  const handleInspect = async (idx: number) => {
    setLoadingIdx(idx);
    setError(null);
    try {
      const b = await inspectTestTce(idx);
      onSelectTestBundle(b);
    } catch (err: any) {
      setError(err?.message || "Failed to inspect selected TCE.");
    } finally {
      setLoadingIdx(null);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-4">
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => setSubTab("test")}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
              subTab === "test"
                ? "bg-sky-500 text-slate-950"
                : "border border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            Held-Out DR24 Test Set (Zero Leakage)
          </button>
          <button
            onClick={() => setSubTab("unk")}
            className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
              subTab === "unk"
                ? "bg-purple-500 text-white"
                : "border border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500"
            }`}
          >
            <Compass className="h-3.5 w-3.5" />
            Unlabeled DR24 UNK Hunter ({unkTotal.toLocaleString()} Stars)
          </button>
        </div>

        {subTab === "test" && (
          <div className="flex gap-1.5">
            {["ALL", "PC", "AFP", "NTP"].map((c) => (
              <button
                key={c}
                onClick={() => setClsFilter(c)}
                className={`rounded-lg px-2.5 py-1 text-xs font-semibold ${
                  clsFilter === c
                    ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40"
                    : "bg-slate-900 text-slate-400 hover:text-slate-200"
                }`}
              >
                {c}
              </button>
            ))}
          </div>
        )}
      </div>

      {error && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-200">
          <span>
            {error} (Render free-tier instances can take ~30s to wake from sleep.)
          </span>
          <button
            onClick={() => loadCurrentTab(true)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-500/25 px-3 py-1.5 font-semibold text-white hover:bg-rose-500/40"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry
          </button>
        </div>
      )}

      <div className="overflow-x-auto rounded-2xl border border-slate-800/80 bg-[#0d1424]/85">
        {loading ? (
          <div className="space-y-2.5 p-6">
            <div className="text-xs text-slate-400">Loading NASA DR24 catalog...</div>
            {[0, 1, 2, 3, 4].map((row) => (
              <div key={row} className="h-8 w-full animate-pulse rounded-lg bg-slate-800/60" />
            ))}
          </div>
        ) : subTab === "test" ? (
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">TCE ID</th>
                <th className="px-4 py-3">KIC Star</th>
                <th className="px-4 py-3">NASA Label</th>
                <th className="px-4 py-3">Period (d)</th>
                <th className="px-4 py-3">Duration (h)</th>
                <th className="px-4 py-3">SNR</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {testItems.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center font-sans text-slate-400">
                    No held-out test TCEs loaded yet. Click Retry above if the API was waking up.
                  </td>
                </tr>
              ) : (
                testItems.map((row) => (
                  <tr key={row.tce_id} className="transition hover:bg-slate-800/35">
                    <td className="px-4 py-2.5 text-slate-200">{row.tce_id}</td>
                    <td className="px-4 py-2.5 text-sky-300">KIC {row.kepid}</td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          row.av_training_set === "PC"
                            ? "bg-emerald-500/20 text-emerald-300"
                            : row.av_training_set === "AFP"
                              ? "bg-rose-500/20 text-rose-300"
                              : "bg-slate-700 text-slate-300"
                        }`}
                      >
                        {row.av_training_set}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-slate-300">{row.period?.toFixed(3) ?? "—"}</td>
                    <td className="px-4 py-2.5 text-slate-300">
                      {row.duration_hours?.toFixed(2) ?? "—"}
                    </td>
                    <td className="px-4 py-2.5 text-slate-300">{row.snr?.toFixed(1) ?? "—"}</td>
                    <td className="px-4 py-2.5 text-right">
                      <button
                        onClick={() => handleInspect(row.h5_idx)}
                        disabled={loadingIdx === row.h5_idx}
                        className="inline-flex items-center gap-1 rounded-lg bg-sky-500/15 px-2.5 py-1 font-sans text-xs font-semibold text-sky-300 hover:bg-sky-500/30"
                      >
                        <Play className="h-3 w-3" />
                        {loadingIdx === row.h5_idx ? "Scoring..." : "Inspect"}
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        ) : (
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">TCE ID</th>
                <th className="px-4 py-3">KIC Star</th>
                <th className="px-4 py-3">Period (d)</th>
                <th className="px-4 py-3">Duration (h)</th>
                <th className="px-4 py-3">Depth (ppm)</th>
                <th className="px-4 py-3">SNR</th>
                <th className="px-4 py-3 text-right">Live NASA Vet</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {unkItems.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center font-sans text-slate-400">
                    No unlabeled UNK candidates loaded yet. Click Retry above if the API was waking up.
                  </td>
                </tr>
              ) : (
                unkItems.map((row) => (
                  <tr key={row.tce_id} className="transition hover:bg-slate-800/35">
                    <td className="px-4 py-2.5 text-slate-200">{row.tce_id}</td>
                    <td className="px-4 py-2.5 text-purple-300">KIC {row.kepid}</td>
                    <td className="px-4 py-2.5 text-slate-300">{row.period.toFixed(4)}</td>
                    <td className="px-4 py-2.5 text-slate-300">{row.duration_hours.toFixed(2)}</td>
                    <td className="px-4 py-2.5 text-slate-300">{row.depth_ppm.toFixed(0)}</td>
                    <td className="px-4 py-2.5 text-emerald-300">{row.snr.toFixed(1)}</td>
                    <td className="px-4 py-2.5 text-right">
                      <button
                        onClick={() => onLiveVetUnk(row)}
                        className="inline-flex items-center gap-1 rounded-lg bg-purple-500/20 px-2.5 py-1 font-sans text-xs font-semibold text-purple-200 hover:bg-purple-500/35"
                      >
                        <Play className="h-3 w-3" />
                        Vet Live
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
