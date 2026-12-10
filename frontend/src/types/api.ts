export type NavTab = "dashboard" | "analyzer" | "species" | "observations" | "ml-lab";

export interface HealthResponse {
  status: string;
  app_env: string;
  onnx_model_ready: boolean;
  active_model_version: string;
}

export interface SpeciesItem {
  index: number;
  ebird_code: string;
  common_name: string;
  scientific_name: string;
  is_bird: boolean;
}

export interface SpeciesCatalogResponse {
  version: string;
  num_classes: number;
  background_label: string;
  classes: SpeciesItem[];
}

export interface RecordingUploadResponse {
  recording_id: string;
  filename: string;
  file_size_bytes: number;
  status: string;
  audio_url: string;
  created_at: string;
}

export interface AnalysisTriggerResponse {
  recording_id: string;
  status: string;
  message: string;
}

export interface DetectionOut {
  id: string;
  recording_id: string;
  model_version_id: string | null;
  species_index: number;
  ebird_code: string;
  common_name: string;
  scientific_name: string;
  start_sec: number;
  end_sec: number;
  confidence: number;
  mean_confidence: number;
  window_count: number;
  created_at: string;
}

export type FeedbackAction = "verified" | "corrected" | "rejected";

export interface AnnotationOut {
  id: string;
  recording_id: string;
  detection_id: string | null;
  action: FeedbackAction;
  corrected_ebird_code: string | null;
  corrected_common_name: string | null;
  corrected_scientific_name: string | null;
  start_sec: number | null;
  end_sec: number | null;
  notes: string | null;
  reviewer: string;
  created_at: string;
}

export interface SpeciesSummaryOut {
  ebird_code: string;
  common_name: string;
  scientific_name: string;
  max_confidence: number;
  detection_count: number;
  total_active_sec: number;
}

export interface RecordingSummaryOut {
  id: string;
  filename: string;
  status: string;
  duration_sec: number | null;
  native_sample_rate: number | null;
  processed_sample_rate: number | null;
  channels: number | null;
  ambient_noise_score: number | null;
  detection_count: number;
  top_species: string | null;
  created_at: string;
  analyzed_at: string | null;
}

export interface AnalysisResultsResponse {
  recording_id: string;
  filename: string;
  status: string;
  error_message: string | null;
  duration_sec: number | null;
  native_sample_rate: number | null;
  processed_sample_rate: number | null;
  channels: number | null;
  ambient_noise_score: number | null;
  model_version: string | null;
  audio_url: string;
  spectrogram_url: string | null;
  detections: DetectionOut[];
  species_summary: SpeciesSummaryOut[];
  annotations: AnnotationOut[];
  created_at: string;
  analyzed_at: string | null;
}

export interface FeedbackRequest {
  recording_id: string;
  detection_id?: string | null;
  action: FeedbackAction;
  corrected_ebird_code?: string | null;
  start_sec?: number | null;
  end_sec?: number | null;
  notes?: string | null;
  reviewer?: string;
}

export interface FeedbackResponse {
  annotation: AnnotationOut;
  message: string;
}

export interface ModelVersionOut {
  id: string;
  version_tag: string;
  arch: string;
  macro_f1: number | null;
  mean_ap: number | null;
  is_active: boolean;
  created_at: string;
}

export interface PerClassMetric {
  index: number;
  ebird_code: string;
  common_name: string;
  precision: number;
  recall: number;
  f1: number;
  average_precision: number | null;
  support: number;
}

export interface ExperimentReport {
  run_name: string;
  arch: string;
  loss: string;
  history: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_macro_f1: number;
    val_mAP: number;
    lr: number;
  }>;
  test_metrics: {
    threshold: number;
    macro_f1: number;
    micro_f1: number;
    mAP: number;
    num_samples: number;
    per_class: PerClassMetric[];
    confusion_matrix: {
      labels: string[];
      common_names: string[];
      matrix: number[][];
    };
  };
}

export interface ModelMetricsResponse {
  active_model: ModelVersionOut | null;
  experiments: Record<string, ExperimentReport>;
  comparison: Record<string, unknown> | null;
  annotation_stats: {
    verified: number;
    corrected: number;
    rejected: number;
  };
}
