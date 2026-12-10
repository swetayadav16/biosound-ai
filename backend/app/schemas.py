"""Pydantic v2 request and response contracts for BioSound AI API v1."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    app_env: str
    onnx_model_ready: bool
    active_model_version: str


class SpeciesItem(BaseModel):
    index: int
    ebird_code: str
    common_name: str
    scientific_name: str
    is_bird: bool


class SpeciesCatalogResponse(BaseModel):
    version: str
    num_classes: int
    background_label: str
    classes: list[SpeciesItem]


class RecordingUploadResponse(BaseModel):
    recording_id: str
    filename: str
    file_size_bytes: int
    status: str
    audio_url: str
    created_at: datetime


class AnalysisTriggerRequest(BaseModel):
    threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    merge_gap_sec: float = Field(default=0.5, ge=0.0, le=5.0)


class AnalysisTriggerResponse(BaseModel):
    recording_id: str
    status: str
    message: str


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    recording_id: str
    model_version_id: str | None
    species_index: int
    ebird_code: str
    common_name: str
    scientific_name: str
    start_sec: float
    end_sec: float
    confidence: float
    mean_confidence: float
    window_count: int
    created_at: datetime


class AnnotationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    recording_id: str
    detection_id: str | None
    action: Literal["verified", "corrected", "rejected"]
    corrected_ebird_code: str | None
    corrected_common_name: str | None
    corrected_scientific_name: str | None
    start_sec: float | None
    end_sec: float | None
    notes: str | None
    reviewer: str
    created_at: datetime


class SpeciesSummaryOut(BaseModel):
    ebird_code: str
    common_name: str
    scientific_name: str
    max_confidence: float
    detection_count: int
    total_active_sec: float


class RecordingSummaryOut(BaseModel):
    id: str
    filename: str
    status: str
    duration_sec: float | None
    native_sample_rate: int | None
    processed_sample_rate: int | None
    channels: int | None
    ambient_noise_score: float | None
    detection_count: int = 0
    top_species: str | None = None
    created_at: datetime
    analyzed_at: datetime | None


class AnalysisResultsResponse(BaseModel):
    recording_id: str
    filename: str
    status: str
    error_message: str | None
    duration_sec: float | None
    native_sample_rate: int | None
    processed_sample_rate: int | None
    channels: int | None
    ambient_noise_score: float | None
    model_version: str | None
    audio_url: str
    spectrogram_url: str | None
    detections: list[DetectionOut]
    species_summary: list[SpeciesSummaryOut]
    annotations: list[AnnotationOut]
    created_at: datetime
    analyzed_at: datetime | None


class FeedbackRequest(BaseModel):
    recording_id: str
    detection_id: str | None = None
    action: Literal["verified", "corrected", "rejected"]
    corrected_ebird_code: str | None = None
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, ge=0.0)
    notes: str | None = Field(default=None, max_length=1000)
    reviewer: str = Field(default="local_researcher", max_length=128)


class FeedbackResponse(BaseModel):
    annotation: AnnotationOut
    message: str


class ModelVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    version_tag: str
    arch: str
    macro_f1: float | None
    mean_ap: float | None
    is_active: bool
    created_at: datetime


class ModelMetricsResponse(BaseModel):
    active_model: ModelVersionOut | None
    experiments: dict[str, Any]
    comparison: dict[str, Any] | None
    annotation_stats: dict[str, int]
