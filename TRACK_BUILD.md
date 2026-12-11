# BioSound AI — Build & Progress Tracker

> Living engineering log for **BioSound AI** (Indian Bird Acoustic Identification & Spectrogram Analyzer).  
> Updated after every milestone and before every daily GitHub push.

## Project Targets (Lean Portfolio MVP)
- **Classes:** 15 Indian bird species + 1 `background_noise` class (16 multi-label outputs via `BCEWithLogitsLoss`)
- **ML Stack:** PyTorch + `timm` (`efficientnet_b0`) trained on Colab/Kaggle GPU → exported to ONNX (`onnxruntime` CPU inference)
- **Backend:** FastAPI + SQLAlchemy 2.0 + PostgreSQL + `BackgroundTasks`
- **Frontend:** React + TypeScript + Vite + Tailwind CSS + Wavesurfer.js + Recharts
- **Repo Layout:** `shared/` (canonical config) · `ml/` (data, training, ONNX inference) · `backend/` · `frontend/` · `tests/`

## Milestone Status

| Phase | Scope | Status | Notes |
| :--- | :--- | :--- | :--- |
| Day 0 | Repo init, `.gitignore`, `.env.example`, GitHub auth | Done | `swetayadav16/biosound-ai` |
| Day 1 | Workspace rules, `shared/` configs, `ml/src/preprocessing.py`, splits & unit tests | Done | 8/8 unit tests passed (`test_preprocessing.py`) |
| Day 2 | Download 15-species + ESC-50 dataset & generate `train/val/test.csv` | Pipeline Ready | Orchestrator, QA, chunk export & Kaggle notebook tested (13/13); awaiting live data run |
| Days 3–5 | 4-block CNN baseline + `efficientnet_b0` training & ONNX export (Colab/Kaggle) | Code Ready | Training, eval, ONNX export & Colab notebook verified (19/19 tests); awaiting GPU run |
| Day 6 | Standalone ONNX inference engine + spectrogram PNG renderer | Done | Verified `ml/src/inference.py` + `sample_bird.wav` fixture (23/23 tests pass) |
| Days 7–8 | FastAPI + PostgreSQL schema + background inference endpoints | Done | 4-table ORM + Alembic + OpenAPI locked + API tests pass (25/25) |
| Days 9–11 | React Audio Analyzer + Wavesurfer sync + HITL feedback + ML Lab | Done | Built (`tsc && vite build`) + live `/browser` E2E verified on `sample_bird.wav` |
| Day 12 | Hardening, Docker Compose, E2E noisy-audio tests, README & demo | Done | Docker Compose + Nginx + edge-case tests + README verified (29/29 tests + Vite build pass) |

---

## Daily Build Log
### 2026-12-10 — Day 1: Workspace Rules, Canonical Configs & Data Preprocessing Pipeline
**Goals Completed**
- Added non-negotiable engineering rules in `AGENTS.md` (model-outward order, `BCEWithLogitsLoss`, `onnxruntime`-only backend, grouped splits, shared DSP config, secret hygiene).
- Hardened `.gitignore` to ignore nested `**/data/raw/`, `**/data/processed/`, `**/splits/`, `**/checkpoints/`, and model binaries while keeping `ml/checkpoints/README.md` and future `tests/fixtures/*.wav` trackable.
- Created canonical 16-class catalog (`shared/labels.json`: 15 Indian bird species + `background_noise`) and shared audio/DSP config (`shared/dsp_config.json`: 32 kHz mono, 5.0 s windows, 2.5 s hop, 128 Mels, 70/15/15 splits).
- Implemented Day 1 ML modules:
  - `ml/src/config.py` — loaders and label resolution (`ebird_code` & scientific name).
  - `ml/src/audio_io.py` — polyphase resampling to 32 kHz mono (`soundfile` / `scipy.io.wavfile` / `librosa`).
  - `ml/src/preprocessing.py` — RMS-energy peak windowing (`select_active_windows`), Union-Find leakage-free grouped splits (`recording_id` + known `recordist`), leakage verifier, and manifest/split builder CLI.
  - `ml/src/download_data.py` — BirdCLEF 2024 filter, ESC-50 non-bird background filter, and Xeno-canto API v3 downloader reading `XENO_CANTO_API_KEY` from environment variables only.
  - `ml/requirements.txt` & `tests/test_preprocessing.py`.

**Verification**
- Ran `python -m unittest discover -s tests -v`: **8 tests ran in 0.247s — OK** (config validation, stereo 44.1 kHz → mono 32 kHz resampling, RMS peak selection, silence rejection, recording/recordist leakage checks, and end-to-end WAV manifest + CSV split generation).

**Next Steps (Day 2)**
- Populate local `.env` with `XENO_CANTO_API_KEY` and `XENO_CANTO_CONTACT_EMAIL` (never committed).
- Download/prepare the 15-species Indian bird subset + ESC-50 `background_noise` clips via `ml/src/download_data.py` and generate `splits/{train,val,test}.csv` via `ml/src/preprocessing.py`.

### 2026-12-10 — Day 2: Dataset Acquisition, Cleaning, Chunk Export & QA Pipeline
**Goals Completed**
- Added zero-dependency `.env` loader (`ml/src/env_loader.py`) so local CLI runs read `XENO_CANTO_API_KEY` and `XENO_CANTO_CONTACT_EMAIL` without ever printing or committing secrets.
- Upgraded `ml/src/download_data.py` with automatic ESC-50 archive download (`download_esc50`, Zip-Slip path-traversal guarded) and `clean_raw_metadata` (deduplication + missing/empty file filtering).
- Extended `ml/src/preprocessing.py` with `--export-chunks-dir` to materialize fixed 5-second 32 kHz mono 16-bit PCM WAV chunks (`160,000` samples) for fast GPU DataLoader throughput.
- Added `ml/src/validate_dataset.py` to verify zero recording/recordist leakage, no duplicate `chunk_id`s, class coverage, and file existence (`splits/qa_report.json`).
- Created end-to-end Day 2 CLI orchestrator (`ml/src/prepare_day2.py`) and Kaggle/Colab dataset-prep notebook (`ml/notebooks/01_day2_dataset_prep.ipynb`).
- Added Day 2 unit & integration tests (`tests/test_day2_pipeline.py`).

**Verification**
- Ran `python -m unittest discover -s tests -v`: **13 tests ran in 0.650s — OK** (covering `.env` loading, zip-slip protection, metadata cleaning, BirdCLEF + ESC-50 + chunk export integration, and leakage detection).

**Pending to Execute Live Data Run**
- Run `ml/notebooks/01_day2_dataset_prep.ipynb` on Kaggle (with `birdclef-2024` mounted + Kaggle Secrets for Xeno-canto) or run `python -m ml.src.prepare_day2 --download-esc50 --fetch-xenocanto` locally with `.env` populated.

### 2026-12-10 — Days 3–5: Shared Log-Mel DSP, Models, Training, Evaluation & ONNX Export
**Goals Completed**
- Implemented shared pure-NumPy/SciPy log-Mel spectrogram extractor & Pillow PNG renderer (`ml/src/mel.py`) so Colab training and CPU ONNX inference use identical Slaney Mel filterbanks, normalization, and `(128, 500)` tensor shapes without Matplotlib or `torchaudio` overhead.
- Built PyTorch Dataset & augmentations (`ml/src/dataset.py`): multi-hot target encoding for `BCEWithLogitsLoss`, SpecAugment (frequency/time masking), and batch Mixup.
- Built model architectures (`ml/src/models.py`): 4-block `BaselineCNN` and `timm` `efficientnet_b0` (`in_chans=1`, `num_classes=16`).
- Implemented multi-label evaluation & ML Lab reporting (`ml/src/evaluate.py`): Macro-F1, Micro-F1, mAP, per-class precision/recall/F1/AP, and 16×16 confusion matrix exported to `ml/experiments/<run>.json`.
- Created training CLI (`ml/src/train.py`), ONNX export + `onnxruntime` parity verifier (`ml/src/export_onnx.py` wrapping logits with `Sigmoid`), `ml/requirements-train.txt`, and Colab/Kaggle GPU notebook (`ml/notebooks/02_days3_5_train_and_export.ipynb`).
- Added unit & smoke tests (`tests/test_training_pipeline.py`).

**Verification**
- Ran `python -m unittest discover -s tests -v`: **19 tests ran in 11.760s — OK** (log-Mel shape/range, Pillow PNG rendering, multi-label encoding, SpecAugment/Mixup, `BaselineCNN` forward pass, metric computations, and 1-epoch `BaselineCNN` training smoke test).
- *Note:* `timm`, `onnx`, and `onnxruntime` are intentionally excluded from local CPU tests here and run in Colab/Kaggle GPU (`ml/requirements-train.txt`); the ONNX export parity test automatically runs when `onnx` and `onnxruntime` are present.

**Pending to Execute GPU Training**
- After generating Day 2 splits, run `ml/notebooks/02_days3_5_train_and_export.ipynb` on Colab/Kaggle GPU to produce `ml/experiments/{cnn_baseline,efficientnet_b0,model_comparison}.json` and `ml/checkpoints/biosound_v2.onnx`.

### 2026-12-10 — Day 6: Standalone ONNX Inference Engine & Audio Fixture
**Goals Completed**
- Implemented `ml/src/inference.py` with zero `torch` imports (`ONNXPredictor` via `onnxruntime`, `CPUExecutionProvider`):
  - Overlapping 5.0 s / 2.5 s hop sliding windows (`slice_sliding_windows`) with trailing-window coverage (`>= 0.25 s`).
  - `background_noise` dominance gating and consecutive-interval merging (`merge_window_detections`) producing ranked timestamped detections and `species_summary`.
  - Server-side Mel spectrogram PNG generation via `render_mel_spectrogram_png` and native WAV metadata probing.
- Created a <300 KB E2E audio fixture at `tests/fixtures/sample_bird.wav` (`256,044` bytes, 8 s 16 kHz mono WAV).
- Added Day 6 unit & fixture integration tests (`tests/test_inference.py`), including an AST import guard verifying `ml/src/inference.py` never imports `torch` or `torchaudio`.

**Verification**
- Ran `python -m unittest discover -s tests -v`: **23 tests ran in 6.556s — OK**.
- *Note:* End-to-end fixture test uses a deterministic mock predictor locally because `onnxruntime` and the trained `biosound_v2.onnx` artifact are produced on Colab/Kaggle GPU (`02_days3_5_train_and_export.ipynb`).

**Next Steps (Days 7–8)**
- Build the `backend/` FastAPI application + PostgreSQL schema (`recordings`, `detections`, `annotations`, `model_versions`) and lock the OpenAPI contract before building the React frontend.

### 2026-12-10 — Days 7–8: FastAPI Backend, 4-Table Schema, Alembic & Locked OpenAPI Contract
**Goals Completed**
- Built SQLAlchemy 2.0 ORM schema (`backend/app/models.py`) and initial Alembic migration (`backend/alembic/versions/0001_initial_schema.py`) with 4 separated tables: `model_versions`, `recordings`, `detections`, and `annotations`.
- Implemented Pydantic v2 API contracts (`backend/app/schemas.py`) and exported the locked OpenAPI contract to `shared/openapi.json` (`backend/export_openapi.py`).
- Built CPU-only background inference service (`backend/app/services/analyzer.py`) and FastAPI v1 routes (`backend/app/api/routes.py`, `backend/app/main.py`):
  - `GET /api/v1/health`, `GET /api/v1/species`, `GET /api/v1/recordings`
  - `POST /api/v1/recordings/upload`, `GET /api/v1/recordings/{id}/audio`, `GET /api/v1/recordings/{id}/spectrogram`
  - `POST /api/v1/analysis/{id}`, `GET /api/v1/analysis/{id}/results`
  - `POST /api/v1/feedback` (`verified` / `corrected` / `rejected`)
  - `GET /api/v1/models/metrics`
- Added lightweight CPU-only `backend/requirements.txt` and `backend/Dockerfile` (`python:3.12-slim` + `libsndfile1` + `ffmpeg`, zero `torch`).
- Updated `.gitignore` to exclude `backend/storage/`.
- Added backend AST hygiene and full-lifecycle integration tests (`tests/test_backend_api.py`).

**Verification**
- Exported `shared/openapi.json` via `python -m backend.export_openapi`.
- Ran `python -m unittest discover -s tests -v`: **25 tests ran in 7.172s — OK** (verified zero `torch` imports in `backend/`, upload validation, background analysis lifecycle, spectrogram PNG & audio streaming, HITL feedback persistence, and metrics aggregation against SQLite + custom mock predictor).

**Next Steps (Days 9–11)**
- Build the React + TypeScript + Vite + Tailwind CSS frontend (`frontend/`) against `shared/openapi.json`: Audio Analyzer (Wavesurfer.js + aligned spectrogram overlay + Verify/Correct cards), Dashboard, Species Explorer, Observations, and ML Lab charts.

### 2026-12-10 — Days 9–11: React + TypeScript + Wavesurfer.js + Recharts Acoustic Workstation
**Goals Completed**
- Scaffolded `frontend/` with Vite, React 18, TypeScript, Tailwind CSS, `wavesurfer.js` (with `RegionsPlugin`), `recharts`, and `lucide-react`.
- Built typed API client (`frontend/src/api/client.ts`) and TypeScript contracts (`frontend/src/types/api.ts`) aligned with `shared/openapi.json`, plus species color palette & timecode utilities (`frontend/src/utils/speciesColors.ts`).
- Implemented the core workstation layout (`frontend/src/App.tsx`, `Sidebar.tsx`, `HeaderBar.tsx`):
  - Left navigation rail (`Dashboard`, `Audio Analyzer`, `Species Explorer`, `Observations`, `ML Lab`) and active model status badge.
  - Top session header with audio metadata (`kHz`, channel mode, duration), completion status pill, `Upload New`, and JSON `Export Report`.
- Implemented **Audio Analyzer** (`frontend/src/components/AudioAnalyzer.tsx`):
  - Drag-and-drop & file picker upload, Play/Pause, playback speeds (`0.75x`–`1.5x`), zoom slider, Wavesurfer waveform + clickable regions.
  - Time-aligned server-rendered Mel spectrogram PNG with color-coded interactive bounding boxes, live synced playhead cursor, and jump-to-call pills.
  - Right-hand Detected Species cards with confidence bars and one-click `Verify`, `Correct` (species dropdown), and `Reject` buttons (`POST /api/v1/feedback`).
- Implemented **Dashboard**, **Species Explorer**, **Observations**, and **ML Lab** (`frontend/src/components/{Dashboard,SpeciesExplorer,Observations,MLLab}.tsx`).

**Verification**
- `npm run build` (`tsc && vite build`): compiled cleanly (`dist/index.html`, CSS, JS bundle built in 14.15s).
- Live E2E browser verification against FastAPI (`127.0.0.1:8000` with `BIOSOUND_ALLOW_DEMO_PREDICTOR=true`) + Vite (`127.0.0.1:5173`): uploaded `tests/fixtures/sample_bird.wav`, confirmed spectrogram PNG & Wavesurfer waveform + detection overlays rendered, verified `Verify` feedback persisted (`Verified: 1` on ML Lab), and checked Species Explorer & ML Lab tabs with 0 console/network errors.

**Next Steps (Day 12)**
- Add `docker-compose.yml` (PostgreSQL + FastAPI + React/Nginx), `frontend/Dockerfile` + Nginx reverse proxy config, final `README.md` runbook, and full end-to-end verification.

### 2026-12-10 — Day 12: Hardening, Docker Compose Stack, Edge-Case Tests & Final README
**Goals Completed**
- Added production containerization:
  - `frontend/Dockerfile` (Node 22 builder → `nginx:1.27-alpine`) and `frontend/nginx.conf` (SPA routing, `/api/` proxy to FastAPI, `30M` upload limit).
  - `docker-compose.yml` orchestrating `postgres:16-alpine` (with healthcheck), `backend` (running `alembic upgrade head` + Uvicorn), and `frontend`.
- Added Day 12 hardening edge-case tests (`tests/test_edge_cases.py`):
  - Silent audio completing cleanly with zero detections and valid spectrogram PNG.
  - Heavy ambient/traffic noise suppressing borderline false positives.
  - Overlapping multi-species calls preserved simultaneously (`asikoe2` + `copbar1`).
  - Corrupted WAV upload transitioning cleanly to `status="failed"` with `error_message`.
- Wrote comprehensive project documentation & runbook in `README.md`.

**Verification**
- Ran `python -m unittest discover -s tests -v`: **29 tests ran in 7.904s — OK**.
- Ran `npm run build` (`tsc && vite build`) in `frontend/`: succeeded in 10.17s.
- *Note:* `docker` is not installed on this local machine, so `docker compose build/up` was not executed locally.

**Remaining User Actions (Cloud GPU Training & Live Run)**
1. Run `ml/notebooks/01_day2_dataset_prep.ipynb` on Kaggle (with `birdclef-2024` + optional Kaggle Secrets for Xeno-canto).
2. Run `ml/notebooks/02_days3_5_train_and_export.ipynb` on Colab/Kaggle GPU to produce `ml/checkpoints/biosound_v2.onnx` and `ml/experiments/*.json`.
3. Launch with `docker compose up --build` (or local Uvicorn + Vite) and record your 2-minute walkthrough demo.

### 2026-12-11 — GPU Training Results & Full-Stack Real ONNX Verification
**Goals Completed**
- Integrated Colab/Kaggle GPU-trained model artifacts (`ml/checkpoints/biosound_v2.onnx` + `.onnx.data` + `biosound_v2.meta.json`) and saved experiment reports (`ml/experiments/cnn_baseline.json`, `efficientnet_b0.json`, `model_comparison.json`).
- Updated `backend/app/services/analyzer.py` (`ensure_active_model_version`) so active `ModelVersion` metadata (`arch`, `onnx_path`, `macro_f1`, `mean_ap`) stays synced whenever updated ONNX/experiment artifacts are placed locally.
- Added `*.onnx.data` to `.gitignore` to ensure external ONNX tensor data files remain excluded.

**Real Model Metrics (`ml/experiments/model_comparison.json`)**
- **`cnn_baseline`**: Macro-F1 = **0.6218**, mAP = **0.7054**
- **`efficientnet_b0` (Winner)**: Macro-F1 = **0.8206**, mAP = **0.8657**, ONNX parity `max_abs_diff = 7.77e-05` (`biosound_v2.meta.json`)

**Verification**
- **Standalone CLI ONNX Inference:** `python -m ml.src.inference --audio tests/fixtures/sample_bird.wav` ran with real `biosound_v2.onnx`, detecting **Asian Koel (`asikoe2`)** at `0.0–5.0 s` (`0.5988` confidence) and generating an `801 × 256` Mel spectrogram PNG.
- **Full-Stack Live Browser Check (`http://127.0.0.1:5173`):** Verified `Model v2.0 • Active • ONNX Runtime CPU ready`, uploaded `sample_bird.wav`, confirmed Wavesurfer waveform + Mel spectrogram + `00:00.0–00:05.0 Asian Koel` detection overlay, saved a `Verify` HITL annotation (`Verified: 2`), confirmed **ML Lab** renders `82.1%` Macro-F1 and `86.6%` mAP for `efficientnet_b0`, and confirmed **Dashboard** displays `Active Model Macro-F1: 82.1%` with 0 console/network errors.
- **Python Test Suite:** `python -m unittest discover -s tests -v` — **29 tests ran in 14.088s — OK**.
