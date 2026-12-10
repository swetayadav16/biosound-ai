"""Initial 4-table schema: model_versions, recordings, detections, annotations.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-10
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_versions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("version_tag", sa.String(length=64), nullable=False, unique=True),
        sa.Column("arch", sa.String(length=64), nullable=False),
        sa.Column("onnx_path", sa.String(length=512), nullable=False),
        sa.Column("macro_f1", sa.Float(), nullable=True),
        sa.Column("mean_ap", sa.Float(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "recordings",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("content_type", sa.String(length=128), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("audio_path", sa.String(length=512), nullable=False),
        sa.Column("spectrogram_path", sa.String(length=512), nullable=True),
        sa.Column("duration_sec", sa.Float(), nullable=True),
        sa.Column("native_sample_rate", sa.Integer(), nullable=True),
        sa.Column("processed_sample_rate", sa.Integer(), nullable=True),
        sa.Column("channels", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, index=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("ambient_noise_score", sa.Float(), nullable=True),
        sa.Column(
            "model_version_id",
            sa.String(length=36),
            sa.ForeignKey("model_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("analyzed_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "detections",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "recording_id",
            sa.String(length=36),
            sa.ForeignKey("recordings.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "model_version_id",
            sa.String(length=36),
            sa.ForeignKey("model_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("species_index", sa.Integer(), nullable=False),
        sa.Column("ebird_code", sa.String(length=32), nullable=False, index=True),
        sa.Column("common_name", sa.String(length=128), nullable=False),
        sa.Column("scientific_name", sa.String(length=128), nullable=False),
        sa.Column("start_sec", sa.Float(), nullable=False),
        sa.Column("end_sec", sa.Float(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("mean_confidence", sa.Float(), nullable=False),
        sa.Column("window_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "annotations",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "recording_id",
            sa.String(length=36),
            sa.ForeignKey("recordings.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "detection_id",
            sa.String(length=36),
            sa.ForeignKey("detections.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("action", sa.String(length=32), nullable=False),
        sa.Column("corrected_ebird_code", sa.String(length=32), nullable=True),
        sa.Column("corrected_common_name", sa.String(length=128), nullable=True),
        sa.Column("corrected_scientific_name", sa.String(length=128), nullable=True),
        sa.Column("start_sec", sa.Float(), nullable=True),
        sa.Column("end_sec", sa.Float(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("reviewer", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("annotations")
    op.drop_table("detections")
    op.drop_table("recordings")
    op.drop_table("model_versions")
