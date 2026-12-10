"""SQLAlchemy 2.0 ORM models for BioSound AI.

Keeps `detections` (model outputs) strictly separate from `annotations` (human feedback).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db import Base


def _uuid_str() -> str:
    return str(uuid.uuid4())


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ModelVersion(Base):
    """Registered ONNX inference model version and evaluation summary."""

    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    version_tag: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    arch: Mapped[str] = mapped_column(String(64), nullable=False)
    onnx_path: Mapped[str] = mapped_column(String(512), nullable=False)
    macro_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_ap: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)


class Recording(Base):
    """Uploaded audio recording and its analysis lifecycle metadata."""

    __tablename__ = "recordings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(128), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    audio_path: Mapped[str] = mapped_column(String(512), nullable=False)
    spectrogram_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    native_sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    processed_sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="uploaded", nullable=False, index=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    ambient_noise_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    analyzed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    detections: Mapped[list[Detection]] = relationship(
        back_populates="recording", cascade="all, delete-orphan"
    )
    annotations: Mapped[list[Annotation]] = relationship(
        back_populates="recording", cascade="all, delete-orphan"
    )


class Detection(Base):
    """Model-predicted bird species call interval tied to a specific recording & model version."""

    __tablename__ = "detections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    recording_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("recordings.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_version_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    species_index: Mapped[int] = mapped_column(Integer, nullable=False)
    ebird_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    common_name: Mapped[str] = mapped_column(String(128), nullable=False)
    scientific_name: Mapped[str] = mapped_column(String(128), nullable=False)
    start_sec: Mapped[float] = mapped_column(Float, nullable=False)
    end_sec: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    mean_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    window_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    recording: Mapped[Recording] = relationship(back_populates="detections")


class Annotation(Base):
    """Human-in-the-loop verification, correction, or false-positive rejection."""

    __tablename__ = "annotations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    recording_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("recordings.id", ondelete="CASCADE"), nullable=False, index=True
    )
    detection_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("detections.id", ondelete="SET NULL"), nullable=True
    )
    action: Mapped[str] = mapped_column(String(32), nullable=False)  # verified | corrected | rejected
    corrected_ebird_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    corrected_common_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    corrected_scientific_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    start_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    end_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewer: Mapped[str] = mapped_column(String(128), default="local_researcher", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    recording: Mapped[Recording] = relationship(back_populates="annotations")
