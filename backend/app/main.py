"""FastAPI application factory and ASGI entrypoint for BioSound AI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router as v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.db import Base, create_db_engine, create_session_factory
from backend.app.services.analyzer import ensure_active_model_version
from ml.src.inference import PredictorFn


def create_app(
    settings: Settings | None = None,
    *,
    custom_predictor: PredictorFn | None = None,
) -> FastAPI:
    """Create and configure the BioSound AI FastAPI application."""
    cfg = settings or get_settings()
    cfg.storage_dir.mkdir(parents=True, exist_ok=True)
    cfg.audio_dir.mkdir(parents=True, exist_ok=True)
    cfg.spectrogram_dir.mkdir(parents=True, exist_ok=True)

    engine = create_db_engine(cfg.database_url)
    session_factory = create_session_factory(engine)
    Base.metadata.create_all(bind=engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        with session_factory() as db:
            ensure_active_model_version(db, cfg)
        yield
        engine.dispose()

    app = FastAPI(
        title="BioSound AI API",
        version="2.0.0",
        description="Indian Bird Bioacoustic Identification & Spectrogram Analysis API",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.custom_predictor = custom_predictor

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(v1_router)
    return app


app = create_app()
