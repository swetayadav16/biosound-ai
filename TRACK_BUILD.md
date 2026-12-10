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
| Days 3–5 | 4-block CNN baseline + `efficientnet_b0` training & ONNX export (Colab/Kaggle) | Pending | Save metrics to `ml/experiments/*.json` |
| Day 6 | Standalone ONNX inference engine + spectrogram PNG renderer | Pending | Verify via CLI before backend |
| Days 7–8 | FastAPI + PostgreSQL schema + background inference endpoints | Pending | Lock OpenAPI schema before frontend |
| Days 9–11 | React Audio Analyzer + Wavesurfer sync + HITL feedback + ML Lab | Pending | Verify with `/browser` + fixture audio |
| Day 12 | Hardening, Docker Compose, E2E noisy-audio tests, README & demo | Pending | — |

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
