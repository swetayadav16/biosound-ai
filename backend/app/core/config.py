"""Backend application settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ml.src.config import REPO_ROOT


def _normalize_db_url(raw_url: str) -> str:
    """Use psycopg v3 driver when given a standard `postgresql://` URL."""
    if raw_url.startswith("postgresql://"):
        return raw_url.replace("postgresql://", "postgresql+psycopg://", 1)
    return raw_url


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the BioSound AI API."""

    app_env: str
    database_url: str
    storage_dir: Path
    audio_dir: Path
    spectrogram_dir: Path
    onnx_model_path: Path
    experiments_dir: Path
    cors_origins: tuple[str, ...]
    max_upload_bytes: int
    allow_demo_predictor: bool


def get_settings() -> Settings:
    """Load backend settings from environment with safe local development defaults."""
    app_env = os.environ.get("APP_ENV", "development").strip().lower()
    storage_dir = Path(
        os.environ.get("BIOSOUND_STORAGE_DIR", str(REPO_ROOT / "backend" / "storage"))
    ).resolve()
    default_sqlite = f"sqlite:///{(storage_dir / 'biosound_dev.db').as_posix()}"
    raw_db_url = os.environ.get("DATABASE_URL", "").strip() or default_sqlite

    raw_origins = os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    )
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())

    return Settings(
        app_env=app_env,
        database_url=_normalize_db_url(raw_db_url),
        storage_dir=storage_dir,
        audio_dir=storage_dir / "audio",
        spectrogram_dir=storage_dir / "spectrograms",
        onnx_model_path=Path(
            os.environ.get(
                "ONNX_MODEL_PATH",
                str(REPO_ROOT / "ml" / "checkpoints" / "biosound_v2.onnx"),
            )
        ).resolve(),
        experiments_dir=Path(
            os.environ.get(
                "EXPERIMENTS_DIR",
                str(REPO_ROOT / "ml" / "experiments"),
            )
        ).resolve(),
        cors_origins=origins,
        max_upload_bytes=int(os.environ.get("MAX_UPLOAD_MB", "25")) * 1024 * 1024,
        allow_demo_predictor=os.environ.get("BIOSOUND_ALLOW_DEMO_PREDICTOR", "false").lower() == "true",
    )
