"""Audio analysis orchestration and ONNX model registry services."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings
from backend.app.models import Detection, ModelVersion, Recording
from ml.src.inference import ONNXPredictor, PredictorFn, run_inference


def ensure_active_model_version(db: Session, settings: Settings) -> ModelVersion:
    """Ensure the active `ModelVersion` record exists and stays synced with local artifacts."""
    meta_path = settings.onnx_model_path.with_suffix(".meta.json")
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    comp_path = settings.experiments_dir / "model_comparison.json"
    macro_f1: float | None = None
    mean_ap: float | None = None
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        winner = str(comp.get("winner", "efficientnet_b0"))
        if winner in comp and isinstance(comp[winner], dict):
            macro_f1 = comp[winner].get("macro_f1")
            mean_ap = comp[winner].get("mAP")

    arch = str(meta.get("arch", "efficientnet_b0"))
    onnx_path_str = str(settings.onnx_model_path)

    active = db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
    if active is not None:
        updated = False
        if active.arch != arch:
            active.arch = arch
            updated = True
        if active.onnx_path != onnx_path_str:
            active.onnx_path = onnx_path_str
            updated = True
        if macro_f1 is not None and active.macro_f1 != macro_f1:
            active.macro_f1 = macro_f1
            updated = True
        if mean_ap is not None and active.mean_ap != mean_ap:
            active.mean_ap = mean_ap
            updated = True
        if updated:
            db.commit()
            db.refresh(active)
        return active

    mv = ModelVersion(
        version_tag="v2.0",
        arch=arch,
        onnx_path=onnx_path_str,
        macro_f1=macro_f1,
        mean_ap=mean_ap,
        is_active=True,
    )
    db.add(mv)
    db.commit()
    db.refresh(mv)
    return mv


def resolve_predictor(settings: Settings, custom_predictor: PredictorFn | None = None) -> PredictorFn:
    """Return an ONNX CPU predictor (or explicit test/demo predictor when configured)."""
    if custom_predictor is not None:
        return custom_predictor

    if settings.onnx_model_path.exists():
        return ONNXPredictor(settings.onnx_model_path)

    if settings.allow_demo_predictor:
        import numpy as np
        from ml.src.config import load_species_catalog

        catalog = load_species_catalog()

        def _demo_predictor(mels: np.ndarray) -> np.ndarray:
            probs = np.full((mels.shape[0], catalog.num_classes), 0.05, dtype=np.float32)
            # Deterministic energy-guided demo scores when BIOSOUND_ALLOW_DEMO_PREDICTOR=true.
            for idx in range(mels.shape[0]):
                mean_energy = float(np.mean(mels[idx]))
                if mean_energy > 0.15:
                    probs[idx, 1] = 0.86  # Asian Koel
                    if idx % 2 == 1:
                        probs[idx, 2] = 0.74  # Common Myna
                else:
                    probs[idx, catalog.label_to_index(catalog.background_label)] = 0.88
            return probs

        return _demo_predictor

    raise FileNotFoundError(
        f"ONNX model not found at {settings.onnx_model_path}. "
        "Export biosound_v2.onnx from Colab/Kaggle training or set ONNX_MODEL_PATH."
    )


def run_analysis_task(
    recording_id: str,
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    predictor: PredictorFn | None = None,
    threshold: float | None = None,
    merge_gap_sec: float = 0.5,
) -> None:
    """Background task executing sliding-window ONNX inference and spectrogram rendering."""
    with session_factory() as db:
        recording = db.get(Recording, recording_id)
        if recording is None:
            return
        recording.status = "processing"
        recording.error_message = None
        db.commit()

        try:
            active_model = ensure_active_model_version(db, settings)
            resolved_predictor = resolve_predictor(settings, custom_predictor=predictor)

            spec_path = settings.spectrogram_dir / f"{recording.id}.png"
            result = run_inference(
                Path(recording.audio_path),
                model_path=settings.onnx_model_path,
                predictor=resolved_predictor,
                spectrogram_path=spec_path,
                threshold=threshold,
                merge_gap_sec=merge_gap_sec,
            )

            # Replace any prior detections for this recording if re-analyzed.
            db.execute(delete(Detection).where(Detection.recording_id == recording.id))
            for det in result["detections"]:
                db.add(
                    Detection(
                        recording_id=recording.id,
                        model_version_id=active_model.id,
                        species_index=int(det["species_index"]),
                        ebird_code=str(det["ebird_code"]),
                        common_name=str(det["common_name"]),
                        scientific_name=str(det["scientific_name"]),
                        start_sec=float(det["start_sec"]),
                        end_sec=float(det["end_sec"]),
                        confidence=float(det["confidence"]),
                        mean_confidence=float(det["mean_confidence"]),
                        window_count=int(det["window_count"]),
                    )
                )

            audio_meta = result["audio_metadata"]
            recording.duration_sec = audio_meta.get("duration_sec")
            recording.native_sample_rate = audio_meta.get("native_sample_rate")
            recording.processed_sample_rate = audio_meta.get("processed_sample_rate")
            recording.channels = audio_meta.get("channels")
            recording.ambient_noise_score = result.get("ambient_noise_score")
            recording.spectrogram_path = str(spec_path)
            recording.model_version_id = active_model.id
            recording.status = "completed"
            recording.analyzed_at = datetime.now(timezone.utc)
            db.commit()
        except Exception as exc:  # noqa: BLE001
            recording.status = "failed"
            recording.error_message = str(exc)
            db.commit()
