import type {
  AnalysisResultsResponse,
  AnalysisTriggerResponse,
  FeedbackRequest,
  FeedbackResponse,
  HealthResponse,
  ModelMetricsResponse,
  RecordingSummaryOut,
  RecordingUploadResponse,
  SpeciesCatalogResponse,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function apiUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }
  return `${API_BASE}${path}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(apiUrl(path), init);
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const err = (await resp.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // Ignore JSON parse failures on non-JSON error responses.
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const bioSoundApi = {
  getHealth: () => requestJson<HealthResponse>("/api/v1/health"),
  getSpecies: () => requestJson<SpeciesCatalogResponse>("/api/v1/species"),
  listRecordings: (limit = 50) =>
    requestJson<RecordingSummaryOut[]>(`/api/v1/recordings?limit=${limit}`),

  uploadRecording: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<RecordingUploadResponse>("/api/v1/recordings/upload", {
      method: "POST",
      body: form,
    });
  },

  triggerAnalysis: (recordingId: string, threshold?: number) =>
    requestJson<AnalysisTriggerResponse>(`/api/v1/analysis/${recordingId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(threshold !== undefined ? { threshold } : {}),
    }),

  getAnalysisResults: (recordingId: string) =>
    requestJson<AnalysisResultsResponse>(`/api/v1/analysis/${recordingId}/results`),

  submitFeedback: (payload: FeedbackRequest) =>
    requestJson<FeedbackResponse>("/api/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getModelMetrics: () => requestJson<ModelMetricsResponse>("/api/v1/models/metrics"),
};
