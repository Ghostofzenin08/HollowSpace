"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  BarChart3,
  ChevronDown,
  Compass,
  Orbit,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Telescope,
  Upload,
} from "lucide-react";
import BenchmarksPanel from "@/components/BenchmarksPanel";
import ExplorePanel from "@/components/ExplorePanel";
import ScorecardPanel from "@/components/ScorecardPanel";
import { DiagnosticPlots, PrimaryPlots } from "@/components/WorkbenchCharts";
import {
  analyzeStarStream,
  DEFAULT_PRESETS,
  downloadPdfDossier,
  fetchHealth,
  fetchPixelDiagnostic,
  fetchPresets,
  fetchTestCatalog,
  inspectTestTce,
  refoldStar,
  uploadLightCurve,
  type AnalysisBundle,
  type HealthStatus,
  type PixelDiagnostic,
  type PresetTarget,
  type UnkCandidateItem,
} from "@/lib/api";

const UI_STATE_KEY = "hollowspace_ui_v3";
const BUNDLE_STATE_KEY = "hollowspace_bundle_v3";
const PRESETS_STATE_KEY = "hollowspace_presets_v3";

const PRESET_CHIP_LABELS: Record<string, { name: string; tag: string }> = {
  kepler_90i: { name: "Kepler-90i", tag: "Planet" },
  kepler_10b: { name: "Kepler-10b", tag: "Planet" },
  eb_2973509: { name: "KIC 2973509", tag: "Binary" },
  toi_700: { name: "TOI-700", tag: "TESS" },
};

export default function HomePage() {
  const [nav, setNav] = useState<"workbench" | "explore" | "benchmarks">("workbench");
  const [exploreSubTab, setExploreSubTab] = useState<"test" | "unk">("test");
  const [exploreClsFilter, setExploreClsFilter] = useState<string>("ALL");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [apiStatus, setApiStatus] = useState<"connecting" | "online" | "offline">("connecting");
  const [presets, setPresets] = useState<PresetTarget[]>(DEFAULT_PRESETS);

  // Search form & expandable parameters drawer
  const [targetInput, setTargetInput] = useState("KIC 11442793");
  const [mission, setMission] = useState<"auto" | "kepler" | "tess">("auto");
  const [mode, setMode] = useState<"blind" | "manual">("blind");
  const [searchMethod, setSearchMethod] = useState<"bls" | "tls">("bls");
  const [manualPeriod, setManualPeriod] = useState("14.44912");
  const [manualT0, setManualT0] = useState("2.2");
  const [manualDur, setManualDur] = useState("2.70408");
  const [paramsOpen, setParamsOpen] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  // Active analysis & progress state
  const [bundle, setBundle] = useState<AnalysisBundle | null>(null);
  const [initializingBundle, setInitializingBundle] = useState(true);
  const [initError, setInitError] = useState(false);
  const [pixelDiag, setPixelDiag] = useState<PixelDiagnostic | null>(null);
  const [progress, setProgress] = useState<{ step: string; pct: number; message: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [refolding, setRefolding] = useState(false);
  const [loadingPixel, setLoadingPixel] = useState(false);
  const [loadingPdf, setLoadingPdf] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const hydratedRef = useRef(false);
  const userActedRef = useRef(false);
  const scanAbortRef = useRef<AbortController | null>(null);

  const loadWarmup = useCallback((shouldLoadSample: boolean, signal?: AbortSignal) => {
    setApiStatus("connecting");
    fetchHealth(signal)
      .then((h) => {
        setHealth(h);
        setApiStatus("online");
      })
      .catch((err) => {
        if (err?.name !== "AbortError") {
          setHealth(null);
          setApiStatus("offline");
        }
      });

    fetchPresets(signal)
      .then((list) => {
        if (Array.isArray(list) && list.length > 0) {
          setPresets(list);
          try {
            sessionStorage.setItem(PRESETS_STATE_KEY, JSON.stringify(list));
          } catch {
            // ignore storage quota errors
          }
        }
      })
      .catch(() => {});

    if (shouldLoadSample) {
      setInitError(false);
      fetchTestCatalog("PC", signal)
        .then((items) => {
          if (items.length > 0) return inspectTestTce(items[0].h5_idx, signal);
          return null;
        })
        .then((b) => {
          if (b && !userActedRef.current) {
            setBundle(b);
            setApiStatus("online");
          }
          setInitializingBundle(false);
        })
        .catch((err) => {
          if (err?.name !== "AbortError" && !userActedRef.current) {
            setInitError(true);
            setInitializingBundle(false);
          }
        });
    }
  }, []);

  useEffect(() => {
    let restoredBundle = false;
    try {
      const rawUi = sessionStorage.getItem(UI_STATE_KEY);
      if (rawUi) {
        const s = JSON.parse(rawUi);
        if (s.nav === "workbench" || s.nav === "explore" || s.nav === "benchmarks") setNav(s.nav);
        if (s.exploreSubTab === "test" || s.exploreSubTab === "unk") setExploreSubTab(s.exploreSubTab);
        if (typeof s.exploreClsFilter === "string") setExploreClsFilter(s.exploreClsFilter);
        if (typeof s.targetInput === "string") setTargetInput(s.targetInput);
        if (s.mission === "auto" || s.mission === "kepler" || s.mission === "tess") setMission(s.mission);
        if (s.mode === "blind" || s.mode === "manual") setMode(s.mode);
        if (s.searchMethod === "bls" || s.searchMethod === "tls") setSearchMethod(s.searchMethod);
        if (typeof s.manualPeriod === "string") setManualPeriod(s.manualPeriod);
        if (typeof s.manualT0 === "string") setManualT0(s.manualT0);
        if (typeof s.manualDur === "string") setManualDur(s.manualDur);
      }

      const rawPresets = sessionStorage.getItem(PRESETS_STATE_KEY);
      if (rawPresets) {
        const parsed = JSON.parse(rawPresets);
        if (Array.isArray(parsed) && parsed.length > 0) setPresets(parsed);
      }

      const rawBundle = sessionStorage.getItem(BUNDLE_STATE_KEY);
      if (rawBundle) {
        const parsedBundle = JSON.parse(rawBundle);
        if (parsedBundle?.target_id && parsedBundle?.views && parsedBundle?.prediction) {
          setBundle(parsedBundle);
          setInitializingBundle(false);
          restoredBundle = true;
        }
      }
    } catch {
      // ignore corrupted session storage
    }

    hydratedRef.current = true;
    const ac = new AbortController();
    loadWarmup(!restoredBundle, ac.signal);
    return () => {
      ac.abort();
      scanAbortRef.current?.abort();
    };
  }, [loadWarmup]);

  useEffect(() => {
    if (!hydratedRef.current) return;
    try {
      sessionStorage.setItem(
        UI_STATE_KEY,
        JSON.stringify({
          nav,
          exploreSubTab,
          exploreClsFilter,
          targetInput,
          mission,
          mode,
          searchMethod,
          manualPeriod,
          manualT0,
          manualDur,
        })
      );
    } catch {
      // ignore storage quota errors
    }
  }, [
    nav,
    exploreSubTab,
    exploreClsFilter,
    targetInput,
    mission,
    mode,
    searchMethod,
    manualPeriod,
    manualT0,
    manualDur,
  ]);

  useEffect(() => {
    if (!hydratedRef.current || !bundle) return;
    try {
      sessionStorage.setItem(BUNDLE_STATE_KEY, JSON.stringify(bundle));
    } catch {
      // ignore storage quota errors on huge timelines
    }
  }, [bundle]);

  const runLiveAnalysis = async (opts?: {
    target?: string;
    mission?: "auto" | "kepler" | "tess";
    mode?: "blind" | "manual";
    period?: number;
    t0?: number;
    duration_hours?: number;
  }): Promise<AnalysisBundle | null> => {
    userActedRef.current = true;
    scanAbortRef.current?.abort();
    const ac = new AbortController();
    scanAbortRef.current = ac;

    setError(null);
    setInitError(false);
    setPixelDiag(null);
    setBusy(true);
    setNav("workbench");
    setProgress({ step: "starting", pct: 5, message: "Starting inference pipeline..." });

    const reqTarget = opts?.target ?? targetInput;
    const reqMission = opts?.mission ?? mission;
    const reqMode = opts?.mode ?? mode;

    try {
      const result = await analyzeStarStream(
        {
          target: reqTarget,
          mission: reqMission,
          mode: reqMode,
          search_method: searchMethod,
          period: reqMode === "manual" ? (opts?.period ?? parseFloat(manualPeriod)) : undefined,
          t0: reqMode === "manual" ? (opts?.t0 ?? parseFloat(manualT0)) : undefined,
          duration_hours: reqMode === "manual" ? (opts?.duration_hours ?? parseFloat(manualDur)) : undefined,
          max_segments: reqMission === "tess" ? 2 : reqMode === "manual" ? 16 : 6,
        },
        (p) => setProgress(p),
        ac.signal
      );
      setBundle(result);
      setInitializingBundle(false);
      setApiStatus("online");
      if (!health) {
        fetchHealth().then(setHealth).catch(() => {});
      }
      setProgress(null);
      return result;
    } catch (e: any) {
      if (e?.name !== "AbortError") {
        setError(e?.message || "Live analysis failed");
      }
      setProgress(null);
      return null;
    } finally {
      if (scanAbortRef.current === ac) {
        setBusy(false);
      }
    }
  };

  const handlePresetClick = (p: PresetTarget) => {
    setTargetInput(p.target);
    setMission(p.mission);
    setMode(p.mode);
    setManualPeriod(String(p.period));
    setManualT0(String(p.t0));
    setManualDur(String(p.duration_hours));
    runLiveAnalysis({
      target: p.target,
      mission: p.mission,
      mode: p.mode,
      period: p.period,
      t0: p.t0,
      duration_hours: p.duration_hours,
    });
  };

  const handleUpload = async (file: File) => {
    userActedRef.current = true;
    setError(null);
    setPixelDiag(null);
    setBusy(true);
    setProgress({ step: "upload", pct: 45, message: `Parsing ${file.name} and running BLS search...` });
    try {
      const res = await uploadLightCurve(file);
      setBundle(res);
      setInitializingBundle(false);
      setApiStatus("online");
      setProgress(null);
    } catch (e: any) {
      setError(e?.message || "Upload failed");
      setProgress(null);
    } finally {
      setBusy(false);
    }
  };

  const handleRefold = async (period: number, t0: number, durationHours: number) => {
    if (!bundle?.cache_key) return;
    setRefolding(true);
    setError(null);
    try {
      const updated = await refoldStar(bundle.cache_key, period, t0, durationHours);
      setBundle({
        ...updated,
        candidates: bundle.candidates,
        periodogram: bundle.periodogram,
      });
    } catch (e: any) {
      const msg = e?.message || "Re-fold failed";
      const prevCandidates = bundle.candidates;
      const prevPeriodogram = bundle.periodogram;
      if (
        msg.toLowerCase().includes("expired") &&
        (bundle.mission === "kepler" || bundle.mission === "tess")
      ) {
        setRefolding(false);
        const rescanned = await runLiveAnalysis({
          target: bundle.target_id,
          mission: bundle.mission as "kepler" | "tess",
          mode: "manual",
          period,
          t0,
          duration_hours: durationHours,
        });
        if (rescanned) {
          setBundle({
            ...rescanned,
            candidates: prevCandidates,
            periodogram: prevPeriodogram,
          });
        }
        return;
      }
      setError(msg);
    } finally {
      setRefolding(false);
    }
  };

  const handlePixelDiag = async () => {
    if (!bundle || (bundle.mission !== "kepler" && bundle.mission !== "tess")) return;
    setLoadingPixel(true);
    setError(null);
    try {
      const px = await fetchPixelDiagnostic(
        bundle.target_id,
        bundle.mission,
        bundle.ephemeris.period,
        bundle.ephemeris.t0,
        bundle.ephemeris.duration_hours
      );
      setPixelDiag(px);
    } catch (e: any) {
      setError(e?.message || "TPF pixel diagnostic unavailable for this target");
    } finally {
      setLoadingPixel(false);
    }
  };

  const handleDownloadPdf = async () => {
    if (!bundle) return;
    setLoadingPdf(true);
    try {
      await downloadPdfDossier(bundle);
    } catch (e: any) {
      setError(e?.message || "PDF export failed");
    } finally {
      setLoadingPdf(false);
    }
  };

  const handleLiveVetUnk = (item: UnkCandidateItem) => {
    const tgt = `KIC ${item.kepid}`;
    setTargetInput(tgt);
    setMission("kepler");
    setMode("manual");
    setManualPeriod(String(item.period));
    setManualT0(String(item.t0));
    setManualDur(String(item.duration_hours));
    runLiveAnalysis({
      target: tgt,
      mission: "kepler",
      mode: "manual",
      period: item.period,
      t0: item.t0,
      duration_hours: item.duration_hours,
    });
  };

  const missionSummary = mission === "auto" ? "Auto" : mission === "kepler" ? "Kepler" : "TESS";
  const modeSummary = mode === "manual" ? "Manual" : searchMethod.toUpperCase();

  return (
    <div className="min-h-screen bg-[#0B0D10] pb-16 text-[#E6EAF0]">
      {/* Top Instrument Header */}
      <header className="sticky top-0 z-30 border-b border-[#222730] bg-[#0B0D10]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2.5 px-4 py-2.5 sm:px-6">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[#222730] bg-[#13161C] text-[#38BDF8]">
              <Orbit className="h-4 w-4" />
            </div>
            <div className="min-w-0">
              <h1 className="text-sm font-semibold tracking-tight text-[#E6EAF0]">
                HollowSpace
              </h1>
              <p className="truncate text-[11px] text-[#9CA3AF]">
                Transit detection &amp; vetting for Kepler and TESS light curves.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <nav className="flex items-center gap-0.5 rounded-md border border-[#222730] bg-[#13161C] p-0.5">
              <button
                type="button"
                onClick={() => setNav("workbench")}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition ${
                  nav === "workbench"
                    ? "bg-[#222730] text-[#E6EAF0]"
                    : "text-[#9CA3AF] hover:text-[#E6EAF0]"
                }`}
              >
                <Telescope className="h-3.5 w-3.5" />
                Workbench
              </button>
              <button
                type="button"
                onClick={() => setNav("explore")}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition ${
                  nav === "explore"
                    ? "bg-[#222730] text-[#E6EAF0]"
                    : "text-[#9CA3AF] hover:text-[#E6EAF0]"
                }`}
              >
                <Compass className="h-3.5 w-3.5" />
                Catalog
              </button>
              <button
                type="button"
                onClick={() => setNav("benchmarks")}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition ${
                  nav === "benchmarks"
                    ? "bg-[#222730] text-[#E6EAF0]"
                    : "text-[#9CA3AF] hover:text-[#E6EAF0]"
                }`}
              >
                <BarChart3 className="h-3.5 w-3.5" />
                Benchmarks
              </button>
            </nav>

            <button
              type="button"
              onClick={() => {
                if (apiStatus !== "online") loadWarmup(!bundle);
              }}
              className="hidden shrink-0 items-center gap-2 rounded-md border border-[#222730] bg-[#13161C] px-2.5 py-1 text-xs lg:flex"
              title={apiStatus === "offline" ? "Retry API connection" : "Inference backend status"}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health
                    ? "bg-emerald-400"
                    : apiStatus === "connecting"
                      ? "animate-pulse bg-[#38BDF8]"
                      : "bg-rose-400"
                }`}
              />
              <span className="font-mono tabular-nums text-[11px] text-[#9CA3AF]">
                {health
                  ? `${health.inference_engine === "onnxruntime" ? "ONNX" : health.inference_engine.toUpperCase()} · ${health.n_ensemble_members}x`
                  : apiStatus === "connecting"
                    ? "Connecting..."
                    : "Offline · Retry"}
              </span>
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 px-4 pt-5 sm:px-6">
        {nav === "workbench" && (
          <>
            {/* Search Bar / Presets + Expandable Search Parameters Drawer */}
            <section
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                const f = e.dataTransfer.files?.[0];
                if (f) handleUpload(f);
              }}
              className={`rounded-lg border bg-[#13161C] p-4 transition ${
                dragActive ? "border-[#38BDF8]" : "border-[#222730]"
              }`}
            >
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!busy) runLiveAnalysis();
                }}
                className="flex flex-col gap-2 sm:flex-row"
              >
                <div className="relative flex-1">
                  <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[#6B7280]" />
                  <input
                    type="text"
                    value={targetInput}
                    onChange={(e) => setTargetInput(e.target.value)}
                    placeholder="Star, KIC, or TIC (e.g. Kepler-90, TIC 150428135)"
                    className="w-full rounded-md border border-[#222730] bg-[#0B0D10] py-2 pl-9 pr-3 text-sm text-[#E6EAF0] placeholder:text-[#6B7280] focus:border-[#38BDF8] focus:outline-none"
                  />
                </div>

                <button
                  type="button"
                  aria-expanded={paramsOpen}
                  onClick={() => setParamsOpen((v) => !v)}
                  className={`inline-flex items-center justify-between gap-2 rounded-md border px-3 py-2 text-xs font-medium transition ${
                    paramsOpen
                      ? "border-[#38BDF8]/60 bg-[#0B0D10] text-[#E6EAF0]"
                      : "border-[#222730] bg-[#0B0D10] text-[#9CA3AF] hover:border-[#38BDF8]/40 hover:text-[#E6EAF0]"
                  }`}
                >
                  <span className="inline-flex items-center gap-1.5">
                    <SlidersHorizontal className="h-3.5 w-3.5 text-[#38BDF8]" />
                    <span>Search Parameters</span>
                  </span>
                  <span className="font-mono tabular-nums text-[11px] text-[#6B7280]">
                    {missionSummary} · {modeSummary}
                  </span>
                  <ChevronDown
                    className={`h-3.5 w-3.5 text-[#6B7280] transition-transform ${
                      paramsOpen ? "rotate-180" : ""
                    }`}
                  />
                </button>

                <button
                  type="submit"
                  disabled={busy}
                  className="rounded-md bg-[#38BDF8] px-4 py-2 text-xs font-semibold text-[#0B0D10] transition hover:bg-[#60CAFA] disabled:opacity-50"
                >
                  {busy ? "Scanning..." : "Scan"}
                </button>
              </form>

              {/* Expandable Search Parameters Drawer */}
              {paramsOpen && (
                <div className="mt-3 rounded-md border border-[#222730] bg-[#0B0D10] p-3.5">
                  <div className="grid gap-4 md:grid-cols-2">
                    <div>
                      <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
                        Mission
                      </div>
                      <div className="inline-flex w-full rounded-md border border-[#222730] bg-[#13161C] p-0.5 sm:w-auto">
                        {(
                          [
                            { id: "auto", label: "Auto Mission" },
                            { id: "kepler", label: "Kepler" },
                            { id: "tess", label: "TESS" },
                          ] as const
                        ).map((opt) => (
                          <button
                            key={opt.id}
                            type="button"
                            onClick={() => setMission(opt.id)}
                            className={`flex-1 rounded px-3 py-1 text-xs font-medium transition sm:flex-initial ${
                              mission === opt.id
                                ? "bg-[#222730] text-[#E6EAF0]"
                                : "text-[#9CA3AF] hover:text-[#E6EAF0]"
                            }`}
                          >
                            {opt.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div>
                      <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
                        Ephemeris Mode
                      </div>
                      <div className="inline-flex w-full rounded-md border border-[#222730] bg-[#13161C] p-0.5 sm:w-auto">
                        {(
                          [
                            { id: "blind", label: "Blind Search" },
                            { id: "manual", label: "Manual Ephemeris" },
                          ] as const
                        ).map((opt) => (
                          <button
                            key={opt.id}
                            type="button"
                            onClick={() => setMode(opt.id)}
                            className={`flex-1 rounded px-3 py-1 text-xs font-medium transition sm:flex-initial ${
                              mode === opt.id
                                ? "bg-[#222730] text-[#E6EAF0]"
                                : "text-[#9CA3AF] hover:text-[#E6EAF0]"
                            }`}
                          >
                            {opt.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="mt-3 border-t border-[#222730] pt-3">
                    {mode === "blind" ? (
                      <div className="flex flex-wrap items-center gap-3">
                        <span className="text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
                          Periodogram
                        </span>
                        <div className="inline-flex rounded-md border border-[#222730] bg-[#13161C] p-0.5">
                          <button
                            type="button"
                            onClick={() => setSearchMethod("bls")}
                            className={`rounded px-3 py-1 font-mono text-xs transition ${
                              searchMethod === "bls"
                                ? "bg-[#222730] text-[#38BDF8]"
                                : "text-[#9CA3AF] hover:text-[#E6EAF0]"
                            }`}
                          >
                            BLS
                          </button>
                          <button
                            type="button"
                            onClick={() => setSearchMethod("tls")}
                            className={`rounded px-3 py-1 font-mono text-xs transition ${
                              searchMethod === "tls"
                                ? "bg-[#222730] text-[#38BDF8]"
                                : "text-[#9CA3AF] hover:text-[#E6EAF0]"
                            }`}
                          >
                            TLS
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="grid gap-3 sm:grid-cols-3">
                        <div>
                          <label className="block text-[10px] uppercase tracking-wider text-[#6B7280]">
                            Period (days)
                          </label>
                          <input
                            value={manualPeriod}
                            onChange={(e) => setManualPeriod(e.target.value)}
                            className="mt-1 w-full rounded border border-[#222730] bg-[#13161C] px-2.5 py-1.5 font-mono tabular-nums text-xs text-[#E6EAF0] focus:border-[#38BDF8] focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] uppercase tracking-wider text-[#6B7280]">
                            Epoch t0 (BKJD/BTJD)
                          </label>
                          <input
                            value={manualT0}
                            onChange={(e) => setManualT0(e.target.value)}
                            className="mt-1 w-full rounded border border-[#222730] bg-[#13161C] px-2.5 py-1.5 font-mono tabular-nums text-xs text-[#E6EAF0] focus:border-[#38BDF8] focus:outline-none"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] uppercase tracking-wider text-[#6B7280]">
                            Duration (hours)
                          </label>
                          <input
                            value={manualDur}
                            onChange={(e) => setManualDur(e.target.value)}
                            className="mt-1 w-full rounded border border-[#222730] bg-[#13161C] px-2.5 py-1.5 font-mono tabular-nums text-xs text-[#E6EAF0] focus:border-[#38BDF8] focus:outline-none"
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Presets + Compact Light Curve Upload */}
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  {presets.map((p) => {
                    const normalized = PRESET_CHIP_LABELS[p.id];
                    const label = normalized?.name ?? p.name;
                    const tag = normalized?.tag ?? p.badge;
                    const isActive = bundle?.target_id === p.target;
                    return (
                      <button
                        type="button"
                        key={p.id}
                        disabled={busy}
                        onClick={() => handlePresetClick(p)}
                        className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition disabled:opacity-50 ${
                          isActive
                            ? "border-[#38BDF8]/60 bg-[#18202B] text-[#E6EAF0]"
                            : "border-[#222730] bg-[#0B0D10] text-[#E6EAF0] hover:border-[#38BDF8]/50"
                        }`}
                      >
                        <span className="font-medium">{label}</span>
                        <span className="text-[#6B7280]">·</span>
                        <span className="text-[#9CA3AF]">{tag}</span>
                      </button>
                    );
                  })}
                </div>

                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#222730] bg-[#0B0D10] px-2.5 py-1 text-xs text-[#9CA3AF] transition hover:border-[#38BDF8]/50 hover:text-[#E6EAF0]">
                  <Upload className="h-3.5 w-3.5 text-[#38BDF8]" />
                  <span>Upload .csv / .fits</span>
                  <input
                    type="file"
                    accept=".csv,.tsv,.fits,.fit"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleUpload(f);
                    }}
                  />
                </label>
              </div>

              {/* Live SSE Progress Bar */}
              {progress && (
                <div className="mt-3 rounded-md border border-[#222730] bg-[#0B0D10] p-2.5">
                  <div className="flex items-center justify-between font-mono tabular-nums text-xs text-[#E6EAF0]">
                    <span>{progress.message}</span>
                    <span className="text-[#38BDF8]">{progress.pct}%</span>
                  </div>
                  <div className="mt-2 h-1 w-full overflow-hidden rounded-sm bg-[#1C212A]">
                    <div
                      className="h-full bg-[#38BDF8] transition-all duration-300"
                      style={{ width: `${progress.pct}%` }}
                    />
                  </div>
                </div>
              )}

              {error && (
                <div className="mt-3 rounded-md border border-rose-500/35 bg-rose-500/10 p-2.5 text-xs text-rose-300">
                  {error}
                </div>
              )}
            </section>

            {/* Primary Focus Flow: Light Curve & Folded Transit Plot -> Verdict & Diagnostics */}
            {bundle ? (
              <>
                <PrimaryPlots
                  bundle={bundle}
                  onRefold={bundle.cache_key ? handleRefold : undefined}
                  refolding={refolding}
                />
                <ScorecardPanel
                  bundle={bundle}
                  onDownloadPdf={handleDownloadPdf}
                  onRunPixelDiag={handlePixelDiag}
                  loadingPixel={loadingPixel}
                  loadingPdf={loadingPdf}
                />
                <DiagnosticPlots bundle={bundle} pixelDiag={pixelDiag} />
              </>
            ) : initializingBundle ? (
              <div className="space-y-4 rounded-lg border border-[#222730] bg-[#13161C] p-5">
                <div className="flex items-center gap-2.5 text-xs text-[#9CA3AF]">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-[#38BDF8]" />
                  <span className="font-mono">
                    Starting inference server (~30s on cold start)...
                  </span>
                </div>
                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="h-64 animate-pulse rounded border border-[#222730] bg-[#0B0D10]" />
                  <div className="h-64 animate-pulse rounded border border-[#222730] bg-[#0B0D10]" />
                </div>
                <div className="h-32 w-full animate-pulse rounded border border-[#222730] bg-[#0B0D10]" />
              </div>
            ) : initError ? (
              <div className="flex flex-col items-center gap-3 rounded-lg border border-[#222730] bg-[#13161C] p-10 text-center text-xs text-[#9CA3AF]">
                <p>
                  Server waking (~30s on cold start). Retry or pick a preset.
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setInitializingBundle(true);
                    loadWarmup(true);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[#222730] bg-[#0B0D10] px-3.5 py-1.5 text-xs font-medium text-[#E6EAF0] transition hover:border-[#38BDF8]/60"
                >
                  <RefreshCw className="h-3.5 w-3.5 text-[#38BDF8]" />
                  Retry
                </button>
              </div>
            ) : (
              <div className="rounded-lg border border-[#222730] bg-[#13161C] p-12 text-center text-xs text-[#9CA3AF]">
                Select a preset target, search by star ID, or upload a light curve.
              </div>
            )}
          </>
        )}

        {nav === "explore" && (
          <ExplorePanel
            subTab={exploreSubTab}
            onSubTabChange={setExploreSubTab}
            clsFilter={exploreClsFilter}
            onClsFilterChange={setExploreClsFilter}
            onSelectTestBundle={(b) => {
              userActedRef.current = true;
              setBundle(b);
              setInitializingBundle(false);
              setPixelDiag(null);
              setNav("workbench");
            }}
            onLiveVetUnk={handleLiveVetUnk}
          />
        )}

        {nav === "benchmarks" && <BenchmarksPanel />}
      </main>
    </div>
  );
}
