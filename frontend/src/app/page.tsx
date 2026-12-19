"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Compass,
  Orbit,
  Search,
  Telescope,
  Upload,
} from "lucide-react";
import BenchmarksPanel from "@/components/BenchmarksPanel";
import ExplorePanel from "@/components/ExplorePanel";
import ScorecardPanel from "@/components/ScorecardPanel";
import WorkbenchCharts from "@/components/WorkbenchCharts";
import {
  analyzeStarStream,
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

export default function HomePage() {
  const [nav, setNav] = useState<"workbench" | "explore" | "benchmarks">("workbench");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [presets, setPresets] = useState<PresetTarget[]>([]);

  // Search form state
  const [targetInput, setTargetInput] = useState("KIC 11442793");
  const [mission, setMission] = useState<"auto" | "kepler" | "tess">("auto");
  const [mode, setMode] = useState<"blind" | "manual">("blind");
  const [searchMethod, setSearchMethod] = useState<"bls" | "tls">("bls");
  const [manualPeriod, setManualPeriod] = useState("14.44912");
  const [manualT0, setManualT0] = useState("2.2");
  const [manualDur, setManualDur] = useState("2.70408");

  // Active analysis & progress state
  const [bundle, setBundle] = useState<AnalysisBundle | null>(null);
  const [pixelDiag, setPixelDiag] = useState<PixelDiagnostic | null>(null);
  const [progress, setProgress] = useState<{ step: string; pct: number; message: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [refolding, setRefolding] = useState(false);
  const [loadingPixel, setLoadingPixel] = useState(false);
  const [loadingPdf, setLoadingPdf] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    fetchPresets().then(setPresets).catch(() => {});
    // Preload a held-out real Kepler test TCE immediately so the workbench is alive on first paint!
    fetchTestCatalog("PC")
      .then((items) => {
        if (items.length > 0) return inspectTestTce(items[0].h5_idx);
        return null;
      })
      .then((b) => {
        if (b) setBundle(b);
      })
      .catch(() => {});
  }, []);

  const runLiveAnalysis = async (opts?: {
    target?: string;
    mission?: "auto" | "kepler" | "tess";
    mode?: "blind" | "manual";
    period?: number;
    t0?: number;
    duration_hours?: number;
  }) => {
    setError(null);
    setPixelDiag(null);
    setBusy(true);
    setNav("workbench");
    setProgress({ step: "starting", pct: 5, message: "Connecting to HollowSpace SSE pipeline..." });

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
          max_segments: reqMission === "tess" ? 2 : reqMode === "manual" ? 16 : 8,
        },
        (p) => setProgress(p)
      );
      setBundle(result);
      setProgress(null);
    } catch (e: any) {
      setError(e?.message || "Live analysis failed");
      setProgress(null);
    } finally {
      setBusy(false);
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
    setError(null);
    setPixelDiag(null);
    setBusy(true);
    setProgress({ step: "upload", pct: 45, message: `Parsing ${file.name} and running blind BLS search...` });
    try {
      const res = await uploadLightCurve(file);
      setBundle(res);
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
      // Preserve periodogram and candidates from the original blind search
      setBundle({
        ...updated,
        candidates: bundle.candidates,
        periodogram: bundle.periodogram,
      });
    } catch (e: any) {
      setError(e?.message || "Re-fold failed");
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

  return (
    <div className="min-h-screen pb-16">
      {/* Top Navigation Shell */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#060913]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-purple-500 text-slate-950 shadow-lg shadow-sky-500/20">
              <Orbit className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-extrabold tracking-tight text-white">
                  HollowSpace
                </span>
                <span className="rounded-md bg-sky-500/15 px-1.5 py-0.5 font-mono text-[10px] font-bold text-sky-300">
                  v2.0
                </span>
              </div>
              <p className="hidden text-[11px] text-slate-400 sm:block">
                Mission-Agnostic Exoplanet Discovery &amp; Multi-Modal ML Workbench
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-slate-950/70 p-1">
            <button
              onClick={() => setNav("workbench")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                nav === "workbench" ? "bg-sky-500 text-slate-950" : "text-slate-300 hover:text-white"
              }`}
            >
              <Telescope className="h-3.5 w-3.5" />
              Workbench
            </button>
            <button
              onClick={() => setNav("explore")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                nav === "explore" ? "bg-sky-500 text-slate-950" : "text-slate-300 hover:text-white"
              }`}
            >
              <Compass className="h-3.5 w-3.5" />
              Catalog &amp; UNK Hunter
            </button>
            <button
              onClick={() => setNav("benchmarks")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                nav === "benchmarks" ? "bg-sky-500 text-slate-950" : "text-slate-300 hover:text-white"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Benchmarks
            </button>
          </nav>

          <div className="hidden items-center gap-2 rounded-full border border-slate-800 bg-slate-950/70 px-3 py-1.5 text-xs md:flex">
            <Activity
              className={`h-3.5 w-3.5 ${health ? "text-emerald-400" : "text-rose-400"}`}
            />
            <span className="font-mono text-[11px] text-slate-300">
              {health
                ? `${health.inference_engine.toUpperCase()} • ${health.n_ensemble_members}x Ensemble`
                : "API Offline"}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 px-4 pt-6 sm:px-6">
        {nav === "workbench" && (
          <>
            {/* Omnibox Search + Upload + Presets */}
            <section className="rounded-2xl border border-slate-800/80 bg-[#0d1424]/85 p-5 shadow-xl">
              <div className="grid gap-4 lg:grid-cols-12">
                <div className="space-y-3 lg:col-span-8">
                  <div className="flex flex-col gap-2 sm:flex-row">
                    <div className="relative flex-1">
                      <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                      <input
                        type="text"
                        value={targetInput}
                        onChange={(e) => setTargetInput(e.target.value)}
                        placeholder="Enter Star Name, KIC ID, or TIC ID (e.g. Kepler-90, TIC 150428135)..."
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-sm text-white placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
                      />
                    </div>
                    <select
                      value={mission}
                      onChange={(e) => setMission(e.target.value as any)}
                      className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-semibold text-slate-200 focus:border-sky-500 focus:outline-none"
                    >
                      <option value="auto">Auto Mission</option>
                      <option value="kepler">NASA Kepler</option>
                      <option value="tess">NASA TESS (2-min)</option>
                    </select>
                    <select
                      value={mode}
                      onChange={(e) => setMode(e.target.value as any)}
                      className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-semibold text-slate-200 focus:border-sky-500 focus:outline-none"
                    >
                      <option value="blind">Blind Search (No Ephemeris)</option>
                      <option value="manual">Manual Ephemeris</option>
                    </select>
                    <button
                      onClick={() => runLiveAnalysis()}
                      disabled={busy}
                      className="rounded-xl bg-gradient-to-r from-sky-400 to-indigo-400 px-5 py-2 text-xs font-bold text-slate-950 shadow-lg shadow-sky-500/20 transition hover:brightness-110 disabled:opacity-50"
                    >
                      {busy ? "Scanning..." : "Scan Star"}
                    </button>
                  </div>

                  {mode === "manual" ? (
                    <div className="grid grid-cols-3 gap-2">
                      <div>
                        <label className="text-[10px] uppercase text-slate-400">Period (days)</label>
                        <input
                          value={manualPeriod}
                          onChange={(e) => setManualPeriod(e.target.value)}
                          className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] uppercase text-slate-400">Epoch t0 (BKJD/BTJD)</label>
                        <input
                          value={manualT0}
                          onChange={(e) => setManualT0(e.target.value)}
                          className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] uppercase text-slate-400">Duration (hours)</label>
                        <input
                          value={manualDur}
                          onChange={(e) => setManualDur(e.target.value)}
                          className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white"
                        />
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-center gap-3 text-xs text-slate-400">
                      <span>Periodogram Engine:</span>
                      <button
                        onClick={() => setSearchMethod("bls")}
                        className={`rounded-md px-2 py-0.5 font-mono ${
                          searchMethod === "bls"
                            ? "bg-sky-500/20 text-sky-300"
                            : "text-slate-400 hover:text-white"
                        }`}
                      >
                        Astropy BLS (Fast)
                      </button>
                      <button
                        onClick={() => setSearchMethod("tls")}
                        className={`rounded-md px-2 py-0.5 font-mono ${
                          searchMethod === "tls"
                            ? "bg-purple-500/20 text-purple-300"
                            : "text-slate-400 hover:text-white"
                        }`}
                      >
                        Transit Least Squares (TLS)
                      </button>
                    </div>
                  )}

                  {/* Curated Presets */}
                  <div className="flex flex-wrap gap-2 pt-1">
                    {presets.map((p) => (
                      <button
                        key={p.id}
                        disabled={busy}
                        onClick={() => handlePresetClick(p)}
                        className="group rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-1.5 text-left transition hover:border-sky-500/50"
                      >
                        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200 group-hover:text-sky-300">
                          <span>{p.name}</span>
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                            {p.badge}
                          </span>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Drag-and-Drop Custom CSV/FITS Lab */}
                <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-4 text-center transition hover:border-sky-400/70 hover:bg-slate-900/70 lg:col-span-4">
                  <Upload className="h-6 w-6 text-sky-400" />
                  <span className="mt-2 text-xs font-semibold text-slate-200">
                    Upload Custom Light Curve (.csv / .fits)
                  </span>
                  <span className="mt-1 text-[11px] text-slate-400">
                    Kepler, TESS, or PLATO-ready photometry — automatic blind BLS + ONNX vetting
                  </span>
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
                <div className="mt-4 rounded-xl border border-sky-500/30 bg-sky-500/10 p-3">
                  <div className="flex items-center justify-between text-xs text-sky-200">
                    <span className="font-mono">{progress.message}</span>
                    <span className="font-mono font-bold">{progress.pct}%</span>
                  </div>
                  <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
                    <div
                      className="h-full bg-gradient-to-r from-sky-400 to-purple-400 transition-all duration-300"
                      style={{ width: `${progress.pct}%` }}
                    />
                  </div>
                </div>
              )}

              {error && (
                <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
                  {error}
                </div>
              )}
            </section>

            {/* Scorecard + Interactive WebGL Plots */}
            {bundle ? (
              <>
                <ScorecardPanel
                  bundle={bundle}
                  onDownloadPdf={handleDownloadPdf}
                  onRunPixelDiag={handlePixelDiag}
                  loadingPixel={loadingPixel}
                  loadingPdf={loadingPdf}
                />
                <WorkbenchCharts
                  bundle={bundle}
                  pixelDiag={pixelDiag}
                  onRefold={bundle.cache_key ? handleRefold : undefined}
                  refolding={refolding}
                />
              </>
            ) : (
              <div className="rounded-2xl border border-slate-800 bg-[#0d1424]/70 p-12 text-center text-sm text-slate-400">
                Select a preset star above, run a blind search on any KIC/TIC target, or upload a light curve to begin.
              </div>
            )}
          </>
        )}

        {nav === "explore" && (
          <ExplorePanel
            onSelectTestBundle={(b) => {
              setBundle(b);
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
