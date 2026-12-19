/* Typed client for HollowSpace v2 FastAPI + SSE backend. */

function resolveApiBase(): string {
  const raw = process.env.NEXT_PUBLIC_API_URL;
  // Explicit empty string means same-origin (e.g. HuggingFace Spaces single-container mode)
  if (raw === "") return "";
  if (!raw) return "http://localhost:8000";
  const cleaned = raw.trim().replace(/\/$/, "");
  if (cleaned.startsWith("http://") || cleaned.startsWith("https://")) {
    return cleaned;
  }
  // If Render supplied a bare service name without a domain, append .onrender.com
  if (!cleaned.includes(".") && !cleaned.startsWith("localhost")) {
    return `https://${cleaned}.onrender.com`;
  }
  return `https://${cleaned}`;
}

export const API_BASE = resolveApiBase();

export interface HealthStatus {
  status: string;
  version: string;
  inference_engine: string;
  n_ensemble_members: number;
  temperature: number;
}

export interface PresetTarget {
  id: string;
  name: string;
  target: string;
  mission: "kepler" | "tess";
  mode: "blind" | "manual";
  period: number;
  t0: number;
  duration_hours: number;
  badge: string;
  description: string;
}

export interface TransitCandidate {
  rank: number;
  period: number;
  t0: number;
  duration_hours: number;
  depth_ppm: number;
  sde: number;
  snr: number;
  num_transits: number;
}

export interface ScorecardCheck {
  id: string;
  label: string;
  status: "pass" | "warn" | "fail" | "na";
  value: string;
  detail: string;
}

export interface AnalysisBundle {
  cache_key?: string;
  target_id: string;
  mission: string;
  n_points?: number;
  n_segments?: number;
  cadence_minutes?: number;
  av_training_set?: string;
  tce_id?: string;
  search_method?: string;
  ephemeris: {
    period: number;
    t0: number;
    duration_hours: number;
    depth_ppm?: number;
    snr?: number;
  };
  candidates?: TransitCandidate[];
  periodogram?: {
    periods: number[];
    powers: number[];
  };
  timeline?: {
    raw_time?: number[];
    raw_flux?: number[];
    detrended_time: number[];
    detrended_flux: number[];
  };
  views: {
    global_view: number[];
    local_view: number[];
    odd_view: number[];
    even_view: number[];
    secondary_view: number[];
  };
  diagnostics?: {
    flux_trend: number[];
    periodogram_view: number[];
    centroid_x: number[];
    centroid_y: number[];
    has_centroids: boolean;
    num_unfolded_transits: number;
  };
  gradcam: {
    global_cam: number[];
    local_cam: number[];
  };
  prediction: {
    probability: number;
    mean_member_prob: number;
    std_member_prob: number;
    mean_logit: number;
    n_members: number;
    latency_ms?: number;
    engine?: string;
  };
  scorecard: ScorecardCheck[];
}

export interface PixelDiagnostic {
  target: string;
  mission: string;
  shape: [number, number];
  oot_image: number[][];
  diff_image: number[][];
  snr_image: number[][];
  aperture_mask: number[][];
  peak_diff_pixel: [number, number];
  peak_oot_pixel: [number, number];
  peak_offset_pixels: number;
  in_transit_cadences: number;
  oot_cadences: number;
  verdict: string;
}

export interface TestCatalogItem {
  h5_idx: number;
  tce_id: string;
  kepid: number;
  av_training_set: string;
  label: number;
  period: number | null;
  duration_hours: number | null;
  snr: number | null;
}

export interface UnkCandidateItem {
  tce_id: string;
  kepid: number;
  period: number;
  t0: number;
  duration_hours: number;
  depth_ppm: number;
  snr: number;
}

export const DEFAULT_PRESETS: PresetTarget[] = [
  {
    id: "kepler_90i",
    name: "Kepler-90i",
    target: "KIC 11442793",
    mission: "kepler",
    mode: "manual",
    period: 14.44912,
    t0: 2.2,
    duration_hours: 2.70408,
    badge: "Planet",
    description: "Low-SNR super-Earth transit in Kepler-90.",
  },
  {
    id: "kepler_10b",
    name: "Kepler-10b",
    target: "KIC 11904151",
    mission: "kepler",
    mode: "blind",
    period: 0.837495,
    t0: 131.574858,
    duration_hours: 1.811,
    badge: "Planet",
    description: "Rocky ultra-short-period planet; blind search.",
  },
  {
    id: "eb_2973509",
    name: "KIC 2973509",
    target: "KIC 2973509",
    mission: "kepler",
    mode: "manual",
    period: 6.62761,
    t0: 132.547,
    duration_hours: 6.13,
    badge: "Binary",
    description: "Eccentric eclipsing binary with secondary eclipse.",
  },
  {
    id: "toi_700",
    name: "TOI-700",
    target: "TIC 150428135",
    mission: "tess",
    mode: "blind",
    period: 16.0511,
    t0: 1325.32,
    duration_hours: 3.4,
    badge: "TESS",
    description: "TESS 2-min SPOC multi-planet target.",
  },
];

const RETRYABLE_STATUSES = new Set([502, 503, 504]);

async function fetchJsonWithRetry<T>(
  url: string,
  errorLabel: string,
  opts?: { signal?: AbortSignal; retries?: number; timeoutMs?: number }
): Promise<T> {
  const retries = opts?.retries ?? 2;
  const timeoutMs = opts?.timeoutMs ?? 20000;
  let lastErr: Error | null = null;

  for (let attempt = 0; attempt <= retries; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const parentSignal = opts?.signal;
    const onParentAbort = () => controller.abort();
    if (parentSignal) {
      if (parentSignal.aborted) {
        clearTimeout(timer);
        throw new DOMException("Aborted", "AbortError");
      }
      parentSignal.addEventListener("abort", onParentAbort, { once: true });
    }

    try {
      const res = await fetch(url, { signal: controller.signal });
      if (res.ok) {
        return (await res.json()) as T;
      }
      const httpErr = new Error(`${errorLabel} (${res.status})`);
      if (!RETRYABLE_STATUSES.has(res.status)) {
        (httpErr as any).noRetry = true;
      }
      throw httpErr;
    } catch (err: any) {
      if (parentSignal?.aborted || err?.noRetry) {
        throw err;
      }
      lastErr = err instanceof Error ? err : new Error(errorLabel);
      if (attempt >= retries) {
        throw lastErr;
      }
    } finally {
      clearTimeout(timer);
      parentSignal?.removeEventListener("abort", onParentAbort);
    }

    const delayMs = 900 * (attempt + 1);
    await new Promise((resolve) => setTimeout(resolve, delayMs));
  }

  throw lastErr ?? new Error(errorLabel);
}

const STATIC_PRESET_IDS = new Set(["kepler_90i", "kepler_10b", "eb_2973509", "toi_700"]);
const staticPresetCache = new Map<string, AnalysisBundle>();

export function hasStaticPreset(presetId: string): boolean {
  return STATIC_PRESET_IDS.has(presetId);
}

export function seedStaticPresetCache(presetId: string, bundle: AnalysisBundle): void {
  staticPresetCache.set(presetId, bundle);
}

export async function fetchStaticPresetBundle(
  presetId: string,
  signal?: AbortSignal
): Promise<AnalysisBundle | null> {
  if (!STATIC_PRESET_IDS.has(presetId)) return null;
  const cached = staticPresetCache.get(presetId);
  if (cached) return cached;
  try {
    const res = await fetch(`/presets/${presetId}.json`, { signal });
    if (!res.ok) return null;
    const bundle = (await res.json()) as AnalysisBundle;
    staticPresetCache.set(presetId, bundle);
    return bundle;
  } catch (err: any) {
    if (err?.name === "AbortError") throw err;
    return null;
  }
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthStatus> {
  return fetchJsonWithRetry<HealthStatus>(`${API_BASE}/api/v1/health`, "API unavailable", {
    signal,
    retries: 4,
    timeoutMs: 20000,
  });
}

export async function fetchPresets(signal?: AbortSignal): Promise<PresetTarget[]> {
  const data = await fetchJsonWithRetry<{ presets: PresetTarget[] }>(
    `${API_BASE}/api/v1/presets`,
    "Failed to load presets",
    { signal, retries: 2, timeoutMs: 12000 }
  );
  return data.presets;
}

export async function fetchTestCatalog(
  avClass?: string,
  signal?: AbortSignal
): Promise<TestCatalogItem[]> {
  const q = avClass && avClass !== "ALL" ? `?av_class=${avClass}&limit=100` : "?limit=100";
  const data = await fetchJsonWithRetry<{ items: TestCatalogItem[] }>(
    `${API_BASE}/api/v1/catalog/test${q}`,
    "Failed to load test catalog",
    { signal, retries: 2, timeoutMs: 20000 }
  );
  return data.items;
}

export async function inspectTestTce(h5Idx: number, signal?: AbortSignal): Promise<AnalysisBundle> {
  return fetchJsonWithRetry<AnalysisBundle>(
    `${API_BASE}/api/v1/catalog/test/${h5Idx}`,
    "Failed to inspect test TCE",
    { signal, retries: 2, timeoutMs: 25000 }
  );
}

export async function fetchUnkLeaderboard(
  minSnr = 12,
  maxPeriod = 35,
  signal?: AbortSignal
): Promise<{ total_unk_catalog: number; filtered_count: number; items: UnkCandidateItem[] }> {
  return fetchJsonWithRetry<{
    total_unk_catalog: number;
    filtered_count: number;
    items: UnkCandidateItem[];
  }>(
    `${API_BASE}/api/v1/catalog/unk-leaderboard?min_snr=${minSnr}&max_period=${maxPeriod}&limit=50`,
    "Failed to load DR24 UNK leaderboard",
    { signal, retries: 2, timeoutMs: 20000 }
  );
}

export async function fetchBenchmarks(signal?: AbortSignal): Promise<{
  report: Record<string, any>;
  curves: Record<string, any>;
}> {
  return fetchJsonWithRetry<{ report: Record<string, any>; curves: Record<string, any> }>(
    `${API_BASE}/api/v1/benchmarks`,
    "Failed to load benchmarks",
    { signal, retries: 2, timeoutMs: 20000 }
  );
}

export async function analyzeStarStream(
  payload: {
    target: string;
    mission: "auto" | "kepler" | "tess";
    mode: "blind" | "manual";
    search_method: "bls" | "tls";
    period?: number;
    t0?: number;
    duration_hours?: number;
    max_segments?: number;
  },
  onProgress: (step: { step: string; pct: number; message: string }) => void,
  signal?: AbortSignal
): Promise<AnalysisBundle> {
  const res = await fetch(`${API_BASE}/api/v1/analyze/star/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`Stream request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: AnalysisBundle | null = null;

  const processChunk = (chunk: string) => {
    let eventType = "message";
    let dataStr = "";
    for (const line of chunk.split(/\r?\n/)) {
      if (line.startsWith("event:")) eventType = line.slice(6).trim();
      else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
    }
    if (!dataStr) return;
    const parsed = JSON.parse(dataStr);
    if (eventType === "progress") {
      onProgress(parsed);
    } else if (eventType === "complete") {
      finalResult = parsed as AnalysisBundle;
    } else if (eventType === "error") {
      throw new Error(parsed.detail || "Analysis failed");
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: !done });
    }
    const chunks = buffer.split(/\r?\n\r?\n/);
    buffer = chunks.pop() || "";
    for (const chunk of chunks) {
      processChunk(chunk);
    }
    if (done) {
      if (buffer.trim()) {
        processChunk(buffer);
      }
      break;
    }
  }

  if (!finalResult) {
    throw new Error("Stream ended before returning an analysis bundle.");
  }
  return finalResult;
}

export async function refoldStar(
  cacheKey: string,
  period: number,
  t0: number,
  durationHours: number,
  optimizeT0 = false
): Promise<AnalysisBundle> {
  const res = await fetch(`${API_BASE}/api/v1/analyze/fold`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      cache_key: cacheKey,
      period,
      t0,
      duration_hours: durationHours,
      optimize_t0: optimizeT0,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Interactive refold failed");
  }
  return res.json();
}

export async function uploadLightCurve(file: File): Promise<AnalysisBundle> {
  const form = new FormData();
  form.append("file", file);
  form.append("mode", "blind");
  const res = await fetch(`${API_BASE}/api/v1/analyze/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "File upload analysis failed");
  }
  return res.json();
}

export async function fetchPixelDiagnostic(
  target: string,
  mission: "kepler" | "tess",
  period: number,
  t0: number,
  durationHours: number
): Promise<PixelDiagnostic> {
  const res = await fetch(`${API_BASE}/api/v1/diagnostics/pixel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      target,
      mission,
      period,
      t0,
      duration_hours: durationHours,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Pixel diagnostic unavailable");
  }
  return res.json();
}

export async function downloadPdfDossier(bundle: AnalysisBundle): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/report/pdf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      target_id: bundle.target_id,
      mission: bundle.mission,
      ephemeris: bundle.ephemeris,
      prediction: bundle.prediction,
      views: bundle.views,
      gradcam: bundle.gradcam,
      scorecard: bundle.scorecard,
    }),
  });
  if (!res.ok) throw new Error("Failed to generate PDF dossier");
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `HollowSpace_${bundle.target_id.replace(/\s+/g, "_")}_dossier.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
