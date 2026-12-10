"""FastAPI v1 routes for BioSound AI."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.app.models import Annotation, Detection, ModelVersion, Recording
from backend.app.schemas import (
    AnalysisResultsResponse,
    AnalysisTriggerRequest,
    AnalysisTriggerResponse,
    AnnotationOut,
    DetectionOut,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelMetricsResponse,
    ModelVersionOut,
    RecordingSummaryOut,
    RecordingUploadResponse,
    SpeciesCatalogResponse,
    SpeciesItem,
    SpeciesSummaryOut,
)
from backend.app.services.analyzer import ensure_active_model_version, run_analysis_task
from ml.src.config import load_species_catalog
from ml.src.inference import summarize_species

ALLOWED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".ogg", ".flac"})

router = APIRouter(prefix="/api/v1", tags=["biosound-v1"])


def get_db(request: Request):
    session_factory = request.app.state.session_factory
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request, db: Session = Depends(get_db)) -> HealthResponse:
    settings = request.app.state.settings
    active = ensure_active_model_version(db, settings)
    return HealthResponse(
        status="ok",
        app_env=settings.app_env,
        onnx_model_ready=settings.onnx_model_path.exists(),
        active_model_version=active.version_tag,
    )


@router.get("/species", response_model=SpeciesCatalogResponse)
def list_species() -> SpeciesCatalogResponse:
    catalog = load_species_catalog()
    return SpeciesCatalogResponse(
        version="1.0.0",
        num_classes=catalog.num_classes,
        background_label=catalog.background_label,
        classes=[
            SpeciesItem(
                index=sp.index,
                ebird_code=sp.ebird_code,
                common_name=sp.common_name,
                scientific_name=sp.scientific_name,
                is_bird=sp.is_bird,
            )
            for sp in catalog.classes
        ],
    )


@router.get("/recordings", response_model=list[RecordingSummaryOut])
def list_recordings(limit: int = 50, db: Session = Depends(get_db)) -> list[RecordingSummaryOut]:
    recs = db.scalars(
        select(Recording)
        .options(selectinload(Recording.detections))
        .order_by(Recording.created_at.desc())
        .limit(min(limit, 200))
    ).all()

    items: list[RecordingSummaryOut] = []
    for rec in recs:
        ordered = sorted(rec.detections, key=lambda d: -d.confidence)
        items.append(
            RecordingSummaryOut(
                id=rec.id,
                filename=rec.filename,
                status=rec.status,
                duration_sec=rec.duration_sec,
                native_sample_rate=rec.native_sample_rate,
                processed_sample_rate=rec.processed_sample_rate,
                channels=rec.channels,
                ambient_noise_score=rec.ambient_noise_score,
                detection_count=len(ordered),
                top_species=ordered[0].common_name if ordered else None,
                created_at=rec.created_at,
                analyzed_at=rec.analyzed_at,
            )
        )
    return items


@router.post("/recordings/upload", response_model=RecordingUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_recording(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> RecordingUploadResponse:
    settings = request.app.state.settings
    raw_name = Path(file.filename or "recording.wav").name
    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded audio file is empty.")
    if len(payload) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds max size of {settings.max_upload_bytes // (1024 * 1024)} MB.",
        )

    recording_id = str(uuid.uuid4())
    settings.audio_dir.mkdir(parents=True, exist_ok=True)
    dest_path = (settings.audio_dir / f"{recording_id}{ext}").resolve()
    dest_path.write_bytes(payload)

    rec = Recording(
        id=recording_id,
        filename=raw_name,
        content_type=file.content_type or "application/octet-stream",
        file_size_bytes=len(payload),
        audio_path=str(dest_path),
        status="uploaded",
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    return RecordingUploadResponse(
        recording_id=rec.id,
        filename=rec.filename,
        file_size_bytes=rec.file_size_bytes,
        status=rec.status,
        audio_url=f"/api/v1/recordings/{rec.id}/audio",
        created_at=rec.created_at,
    )


@router.get("/recordings/{recording_id}/audio")
def get_recording_audio(recording_id: str, request: Request, db: Session = Depends(get_db)) -> FileResponse:
    rec = db.get(Recording, recording_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Recording not found.")
    audio_path = Path(rec.audio_path).resolve()
    if not str(audio_path).startswith(str(request.app.state.settings.storage_dir)) or not audio_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file unavailable.")
    return FileResponse(audio_path, media_type=rec.content_type, filename=rec.filename)


@router.get("/recordings/{recording_id}/spectrogram")
def get_recording_spectrogram(
    recording_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> FileResponse:
    rec = db.get(Recording, recording_id)
    if rec is None or not rec.spectrogram_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Spectrogram not available.")
    spec_path = Path(rec.spectrogram_path).resolve()
    if not str(spec_path).startswith(str(request.app.state.settings.storage_dir)) or not spec_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Spectrogram PNG missing.")
    return FileResponse(spec_path, media_type="image/png", filename=f"{rec.id}_spectrogram.png")


@router.post(
    "/analysis/{recording_id}",
    response_model=AnalysisTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_analysis(
    recording_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    body: AnalysisTriggerRequest | None = None,
    db: Session = Depends(get_db),
) -> AnalysisTriggerResponse:
    rec = db.get(Recording, recording_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Recording not found.")

    rec.status = "processing"
    db.commit()

    params = body or AnalysisTriggerRequest()
    background_tasks.add_task(
        run_analysis_task,
        recording_id,
        request.app.state.session_factory,
        request.app.state.settings,
        predictor=request.app.state.custom_predictor,
        threshold=params.threshold,
        merge_gap_sec=params.merge_gap_sec,
    )
    return AnalysisTriggerResponse(
        recording_id=recording_id,
        status="processing",
        message="Analysis queued in background.",
    )


@router.get("/analysis/{recording_id}/results", response_model=AnalysisResultsResponse)
def get_analysis_results(recording_id: str, db: Session = Depends(get_db)) -> AnalysisResultsResponse:
    rec = db.scalar(
        select(Recording)
        .where(Recording.id == recording_id)
        .options(selectinload(Recording.detections), selectinload(Recording.annotations))
    )
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Recording not found.")

    sorted_detections = sorted(rec.detections, key=lambda d: (-d.confidence, d.start_sec))
    det_dicts = [
        {
            "ebird_code": d.ebird_code,
            "common_name": d.common_name,
            "scientific_name": d.scientific_name,
            "start_sec": d.start_sec,
            "end_sec": d.end_sec,
            "confidence": d.confidence,
        }
        for d in sorted_detections
    ]
    species_summary = [SpeciesSummaryOut(**item) for item in summarize_species(det_dicts)]

    model_tag: str | None = None
    if rec.model_version_id:
        mv = db.get(ModelVersion, rec.model_version_id)
        model_tag = mv.version_tag if mv else None

    spec_url = f"/api/v1/recordings/{rec.id}/spectrogram" if rec.spectrogram_path else None
    sorted_annotations = sorted(rec.annotations, key=lambda a: a.created_at, reverse=True)

    return AnalysisResultsResponse(
        recording_id=rec.id,
        filename=rec.filename,
        status=rec.status,
        error_message=rec.error_message,
        duration_sec=rec.duration_sec,
        native_sample_rate=rec.native_sample_rate,
        processed_sample_rate=rec.processed_sample_rate,
        channels=rec.channels,
        ambient_noise_score=rec.ambient_noise_score,
        model_version=model_tag,
        audio_url=f"/api/v1/recordings/{rec.id}/audio",
        spectrogram_url=spec_url,
        detections=[DetectionOut.model_validate(d) for d in sorted_detections],
        species_summary=species_summary,
        annotations=[AnnotationOut.model_validate(a) for a in sorted_annotations],
        created_at=rec.created_at,
        analyzed_at=rec.analyzed_at,
    )


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def submit_feedback(payload: FeedbackRequest, db: Session = Depends(get_db)) -> FeedbackResponse:
    rec = db.get(Recording, payload.recording_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Recording not found.")

    det: Detection | None = None
    if payload.detection_id is not None:
        det = db.get(Detection, payload.detection_id)
        if det is None or det.recording_id != rec.id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Detection not found for the specified recording.",
            )

    catalog = load_species_catalog()
    corr_code: str | None = None
    corr_common: str | None = None
    corr_sci: str | None = None

    if payload.action == "corrected":
        if not payload.corrected_ebird_code:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="corrected_ebird_code is required when action is 'corrected'.",
            )
        resolved = catalog.resolve_label(payload.corrected_ebird_code)
        if resolved is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown species code: {payload.corrected_ebird_code}",
            )
        sp = catalog.by_code[resolved]
        corr_code, corr_common, corr_sci = sp.ebird_code, sp.common_name, sp.scientific_name
    elif payload.action == "verified" and det is not None:
        corr_code, corr_common, corr_sci = det.ebird_code, det.common_name, det.scientific_name

    annotation = Annotation(
        recording_id=rec.id,
        detection_id=det.id if det else None,
        action=payload.action,
        corrected_ebird_code=corr_code,
        corrected_common_name=corr_common,
        corrected_scientific_name=corr_sci,
        start_sec=payload.start_sec if payload.start_sec is not None else (det.start_sec if det else None),
        end_sec=payload.end_sec if payload.end_sec is not None else (det.end_sec if det else None),
        notes=payload.notes,
        reviewer=payload.reviewer,
    )
    db.add(annotation)
    db.commit()
    db.refresh(annotation)

    return FeedbackResponse(
        annotation=AnnotationOut.model_validate(annotation),
        message=f"Recorded '{payload.action}' annotation.",
    )


@router.get("/models/metrics", response_model=ModelMetricsResponse)
def get_model_metrics(request: Request, db: Session = Depends(get_db)) -> ModelMetricsResponse:
    settings = request.app.state.settings
    active = ensure_active_model_version(db, settings)

    experiments: dict[str, Any] = {}
    comparison: dict[str, Any] | None = None
    if settings.experiments_dir.exists():
        for json_file in sorted(settings.experiments_dir.glob("*.json")):
            data = json.loads(json_file.read_text(encoding="utf-8"))
            if json_file.name == "model_comparison.json":
                comparison = data
            else:
                experiments[json_file.stem] = data

    counts_raw = db.execute(
        select(Annotation.action, func.count(Annotation.id)).group_by(Annotation.action)
    ).all()
    annotation_stats = {"verified": 0, "corrected": 0, "rejected": 0}
    for action, cnt in counts_raw:
        if action in annotation_stats:
            annotation_stats[action] = int(cnt)

    return ModelMetricsResponse(
        active_model=ModelVersionOut.model_validate(active),
        experiments=experiments,
        comparison=comparison,
        annotation_stats=annotation_stats,
    )
