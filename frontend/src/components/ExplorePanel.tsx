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
              setError(err?.message || "Failed to load DR24 test catalog.");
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
              setError(err?.message || "Failed to load DR24 UNK catalog.");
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
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#222730] bg-[#13161C] p-3.5">
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setSubTab("test")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
              subTab === "test"
                ? "bg-[#38BDF8] text-[#0B0D10] font-semibold"
                : "border border-[#222730] bg-[#0B0D10] text-[#9CA3AF] hover:text-[#E6EAF0]"
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            DR24 Test Holdout
          </button>
          <button
            type="button"
            onClick={() => setSubTab("unk")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
              subTab === "unk"
                ? "bg-[#38BDF8] text-[#0B0D10] font-semibold"
                : "border border-[#222730] bg-[#0B0D10] text-[#9CA3AF] hover:text-[#E6EAF0]"
            }`}
          >
            <Compass className="h-3.5 w-3.5" />
            <span className="tabular-nums">DR24 UNK ({unkTotal.toLocaleString()})</span>
          </button>
        </div>

        {subTab === "test" && (
          <div className="flex gap-1.5">
            {["ALL", "PC", "AFP", "NTP"].map((c) => (
              <button
                type="button"
                key={c}
                onClick={() => setClsFilter(c)}
                className={`rounded border px-2.5 py-1 font-mono text-xs transition ${
                  clsFilter === c
                    ? "border-[#38BDF8]/60 bg-[#18202B] text-[#E6EAF0]"
                    : "border-[#222730] bg-[#0B0D10] text-[#9CA3AF] hover:text-[#E6EAF0]"
                }`}
              >
                {c}
              </button>
            ))}
          </div>
        )}
      </div>

      {error && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-rose-500/35 bg-rose-500/10 p-3.5 text-xs text-rose-300">
          <span>{error} (Cold start may take ~30s.)</span>
          <button
            type="button"
            onClick={() => loadCurrentTab(true)}
            className="inline-flex items-center gap-1.5 rounded border border-[#222730] bg-[#0B0D10] px-3 py-1 font-medium text-[#E6EAF0] hover:border-[#38BDF8]/60"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry
          </button>
        </div>
      )}

      <div className="overflow-x-auto rounded-lg border border-[#222730] bg-[#13161C]">
        {loading ? (
          <div className="space-y-2.5 p-5">
            <div className="font-mono text-xs text-[#9CA3AF]">
              Starting inference server (~30s on cold start)...
            </div>
            {[0, 1, 2, 3, 4].map((row) => (
              <div key={row} className="h-8 w-full animate-pulse rounded bg-[#0B0D10]" />
            ))}
          </div>
        ) : subTab === "test" ? (
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#222730] bg-[#0B0D10] text-[11px] uppercase tracking-wider text-[#6B7280]">
              <tr>
                <th className="px-4 py-2.5">TCE ID</th>
                <th className="px-4 py-2.5">Target</th>
                <th className="px-4 py-2.5">Label</th>
                <th className="px-4 py-2.5">Period (d)</th>
                <th className="px-4 py-2.5">Duration (h)</th>
                <th className="px-4 py-2.5">SNR</th>
                <th className="px-4 py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#222730] font-mono tabular-nums">
              {testItems.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center font-sans text-[#9CA3AF]">
                    No held-out TCEs loaded. Click Retry if the server was waking up.
                  </td>
                </tr>
              ) : (
                testItems.map((row) => (
                  <tr key={row.tce_id} className="transition hover:bg-[#181C24]">
                    <td className="px-4 py-2.5 text-[#E6EAF0]">{row.tce_id}</td>
                    <td className="px-4 py-2.5 text-[#38BDF8]">KIC {row.kepid}</td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${
                          row.av_training_set === "PC"
                            ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                            : row.av_training_set === "AFP"
                              ? "border-rose-500/35 bg-rose-500/10 text-rose-300"
                              : "border-[#222730] bg-[#0B0D10] text-[#9CA3AF]"
                        }`}
                      >
                        {row.av_training_set}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-[#E6EAF0]">{row.period?.toFixed(3) ?? "—"}</td>
                    <td className="px-4 py-2.5 text-[#E6EAF0]">
                      {row.duration_hours?.toFixed(2) ?? "—"}
                    </td>
                    <td className="px-4 py-2.5 text-[#E6EAF0]">{row.snr?.toFixed(1) ?? "—"}</td>
                    <td className="px-4 py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => handleInspect(row.h5_idx)}
                        disabled={loadingIdx === row.h5_idx}
                        className="inline-flex items-center gap-1 rounded border border-[#222730] bg-[#0B0D10] px-2.5 py-1 font-sans text-xs font-medium text-[#E6EAF0] hover:border-[#38BDF8]/60"
                      >
                        <Play className="h-3 w-3 text-[#38BDF8]" />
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
            <thead className="border-b border-[#222730] bg-[#0B0D10] text-[11px] uppercase tracking-wider text-[#6B7280]">
              <tr>
                <th className="px-4 py-2.5">TCE ID</th>
                <th className="px-4 py-2.5">Target</th>
                <th className="px-4 py-2.5">Period (d)</th>
                <th className="px-4 py-2.5">Duration (h)</th>
                <th className="px-4 py-2.5">Depth (ppm)</th>
                <th className="px-4 py-2.5">SNR</th>
                <th className="px-4 py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#222730] font-mono tabular-nums">
              {unkItems.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center font-sans text-[#9CA3AF]">
                    No unlabeled UNK candidates loaded.
                  </td>
                </tr>
              ) : (
                unkItems.map((row) => (
                  <tr key={row.tce_id} className="transition hover:bg-[#181C24]">
                    <td className="px-4 py-2.5 text-[#E6EAF0]">{row.tce_id}</td>
                    <td className="px-4 py-2.5 text-[#38BDF8]">KIC {row.kepid}</td>
                    <td className="px-4 py-2.5 text-[#E6EAF0]">{row.period.toFixed(4)}</td>
                    <td className="px-4 py-2.5 text-[#E6EAF0]">{row.duration_hours.toFixed(2)}</td>
                    <td className="px-4 py-2.5 text-[#E6EAF0]">{row.depth_ppm.toFixed(0)}</td>
                    <td className="px-4 py-2.5 text-emerald-300">{row.snr.toFixed(1)}</td>
                    <td className="px-4 py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => onLiveVetUnk(row)}
                        className="inline-flex items-center gap-1 rounded border border-[#222730] bg-[#0B0D10] px-2.5 py-1 font-sans text-xs font-medium text-[#E6EAF0] hover:border-[#38BDF8]/60"
                      >
                        <Play className="h-3 w-3 text-[#38BDF8]" />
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
