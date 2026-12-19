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
    snr?: number;
  };
  candidates?: TransitCandidate[];
  periodogram?: {
    periods: number[];
    powers: number[];
  };
  timeline?: {
    raw_time: number[];
    raw_flux: number[];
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

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/api/v1/health`);
  if (!res.ok) throw new Error(`API unavailable (${res.status})`);
  return res.json();
}

export async function fetchPresets(): Promise<PresetTarget[]> {
  const res = await fetch(`${API_BASE}/api/v1/presets`);
  if (!res.ok) throw new Error("Failed to load presets");
  const data = await res.json();
  return data.presets;
}

export async function fetchTestCatalog(avClass?: string): Promise<TestCatalogItem[]> {
  const q = avClass && avClass !== "ALL" ? `?av_class=${avClass}&limit=100` : "?limit=100";
  const res = await fetch(`${API_BASE}/api/v1/catalog/test${q}`);
  if (!res.ok) throw new Error("Failed to load test catalog");
  const data = await res.json();
  return data.items;
}

export async function inspectTestTce(h5Idx: number): Promise<AnalysisBundle> {
  const res = await fetch(`${API_BASE}/api/v1/catalog/test/${h5Idx}`);
  if (!res.ok) throw new Error("Failed to inspect test TCE");
  return res.json();
}

export async function fetchUnkLeaderboard(
  minSnr = 12,
  maxPeriod = 35
): Promise<{ total_unk_catalog: number; filtered_count: number; items: UnkCandidateItem[] }> {
  const res = await fetch(
    `${API_BASE}/api/v1/catalog/unk-leaderboard?min_snr=${minSnr}&max_period=${maxPeriod}&limit=50`
  );
  if (!res.ok) throw new Error("Failed to load DR24 UNK leaderboard");
  return res.json();
}

export async function fetchBenchmarks(): Promise<{
  report: Record<string, any>;
  curves: Record<string, any>;
}> {
  const res = await fetch(`${API_BASE}/api/v1/benchmarks`);
  if (!res.ok) throw new Error("Failed to load benchmarks");
  return res.json();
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
  onProgress: (step: { step: string; pct: number; message: string }) => void
): Promise<AnalysisBundle> {
  const res = await fetch(`${API_BASE}/api/v1/analyze/star/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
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
  durationHours: number
): Promise<AnalysisBundle> {
  const res = await fetch(`${API_BASE}/api/v1/analyze/fold`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      cache_key: cacheKey,
      period,
      t0,
      duration_hours: durationHours,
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
