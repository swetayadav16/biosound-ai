# BioSound AI — Indian Bird Bioacoustic Identification Workstation

BioSound AI is an end-to-end bioacoustics platform for detecting **15 Indian bird species + ambient background noise** from field audio recordings, with sliding-window ONNX CPU inference, server-rendered Mel spectrograms, interactive Wavesurfer.js playback, human-in-the-loop (HITL) verification, and an ML Lab metrics dashboard.

---

## Architecture

```text
Colab / Kaggle GPU Training (PyTorch + timm efficientnet_b0 + BCEWithLogitsLoss)
   ├── shared/dsp_config.json + shared/labels.json (single source of truth)
   ├── ml/experiments/*.json  ──────────────────────▶  ML Lab Charts (Recharts)
   └── ml/checkpoints/biosound_v2.onnx ───────────▶  FastAPI + ONNX Runtime (CPU)
                                                         │
React + Vite + Wavesurfer.js (Regions)  ◀── REST/JSON ───┴──▶ PostgreSQL (Alembic)
  ├── Audio Analyzer (waveform + aligned Mel PNG + Verify/Correct/Reject)
  ├── Dashboard & Observation History
  └── Species Explorer (15 Indian species + background_noise)
```

### Core Engineering Invariants
- **Multi-label objective:** Trained with `BCEWithLogitsLoss` (independent sigmoid probabilities per class) to handle overlapping bird calls and ambient noise.
- **No PyTorch in production backend:** `backend/` uses `onnxruntime` + `numpy`/`scipy`/`soundfile`/`Pillow` (verified by AST tests).
- **Leakage-free splits:** Audio chunks are grouped strictly by `recording_id` and known `recordist` via Union-Find before 70/15/15 train/val/test splitting.
- **Shared DSP pipeline:** Both PyTorch training (`ml/src/dataset.py`) and CPU inference (`ml/src/inference.py`) use `ml/src/mel.py` driven by `shared/dsp_config.json` (`32 kHz` mono, `5.0 s` windows, `2.5 s` inference hop, `128` Mel bands).
- **Separated feedback schema:** `detections` (model intervals) are stored separately from `annotations` (`verified`, `corrected`, `rejected`).

---

## Repository Structure

```text
biosound-ai/
├── shared/
│   ├── labels.json               # Canonical 16 classes (15 Indian birds + background_noise)
│   ├── dsp_config.json           # Shared audio/Mel/split configuration
│   └── openapi.json              # Locked FastAPI OpenAPI schema
├── ml/
│   ├── notebooks/
│   │   ├── 01_day2_dataset_prep.ipynb
│   │   └── 02_days3_5_train_and_export.ipynb
│   ├── src/                      # Preprocessing, dataset, CNN & EfficientNet-B0, eval, ONNX export & inference
│   ├── requirements.txt          # Lightweight CPU/data deps
│   └── requirements-train.txt    # GPU training deps (Colab/Kaggle)
├── backend/
│   ├── alembic/                  # Initial 4-table Postgres migration
│   ├── app/                      # FastAPI routes, SQLAlchemy 2.0 ORM, Pydantic v2 schemas, analyzer
│   ├── Dockerfile                # Slim CPU container (Python 3.12 + libsndfile + ffmpeg)
│   └── requirements.txt
├── frontend/
│   ├── src/                      # React + TypeScript + Tailwind + Wavesurfer.js + Recharts UI
│   ├── Dockerfile                # Multi-stage Node 22 -> Nginx container
│   └── nginx.conf                # SPA + /api reverse proxy (30 MB upload cap)
├── tests/                        # Unit, integration, edge-case tests + <300 KB sample_bird.wav fixture
├── docker-compose.yml            # PostgreSQL + FastAPI + React/Nginx stack
├── TRACK_BUILD.md                # Living daily build log
└── AGENTS.md                     # Workspace engineering rules
```

---

## Quick Start

### 1. Local Development (Backend + Frontend)
1. Copy `.env.example` to `.env` (never commit `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Start the FastAPI backend (uses local SQLite automatically in `development` when `DATABASE_URL` is unset; set `BIOSOUND_ALLOW_DEMO_PREDICTOR=true` if testing UI before exporting `biosound_v2.onnx`):
   ```powershell
   $env:BIOSOUND_ALLOW_DEMO_PREDICTOR = "true"
   python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Swagger docs: `http://127.0.0.1:8000/docs`
3. Start the React frontend:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
   Open `http://127.0.0.1:5173`.

### 2. Docker Compose (PostgreSQL + FastAPI + Nginx)
Place your trained `biosound_v2.onnx` in `ml/checkpoints/` (or set `BIOSOUND_ALLOW_DEMO_PREDICTOR=true` in `.env` for preview mode), then run:
```bash
docker compose up --build
```
- UI: `http://localhost:5173`
- API & Swagger: `http://localhost:8000/docs`

### 3. Dataset Prep & GPU Training (Kaggle / Colab)
1. **Data Prep (Day 2):** Run `ml/notebooks/01_day2_dataset_prep.ipynb` on Kaggle (with `birdclef-2024` mounted and optional `XENO_CANTO_API_KEY` in Kaggle Secrets), or locally:
   ```bash
   python -m ml.src.prepare_day2 --download-esc50 --fetch-xenocanto
   ```
2. **Train & Export (Days 3–5):** Run `ml/notebooks/02_days3_5_train_and_export.ipynb` on Colab/Kaggle T4 GPU to train the 4-block CNN baseline + `efficientnet_b0`, log `ml/experiments/*.json`, and export `ml/checkpoints/biosound_v2.onnx`.

### 4. Standalone CLI Inference
```bash
python -m ml.src.inference --audio tests/fixtures/sample_bird.wav --spectrogram-out spec.png
```

---

## Verification

Run the Python unit, integration, and edge-case test suite:
```bash
python -m unittest discover -s tests -v
```
Build and typecheck the frontend:
```bash
cd frontend && npm run build
```
