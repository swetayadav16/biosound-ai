"""Export the locked FastAPI OpenAPI schema to `shared/openapi.json`."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.main import create_app
from ml.src.config import REPO_ROOT


def export_openapi(output_path: Path | None = None) -> Path:
    dest = output_path or (REPO_ROOT / "shared" / "openapi.json")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        settings = Settings(
            app_env="development",
            database_url=f"sqlite:///{(tmp_dir / 'schema.db').as_posix()}",
            storage_dir=tmp_dir,
            audio_dir=tmp_dir / "audio",
            spectrogram_dir=tmp_dir / "spectrograms",
            onnx_model_path=REPO_ROOT / "ml" / "checkpoints" / "biosound_v2.onnx",
            experiments_dir=REPO_ROOT / "ml" / "experiments",
            cors_origins=("http://localhost:5173",),
            max_upload_bytes=25 * 1024 * 1024,
            allow_demo_predictor=False,
        )
        app = create_app(settings=settings)
        schema = app.openapi()
        app.state.engine.dispose()

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return dest


if __name__ == "__main__":
    out = export_openapi()
    print(f"Exported OpenAPI contract to {out}")
