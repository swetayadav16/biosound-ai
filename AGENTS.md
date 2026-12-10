# BioSound AI — Workspace Engineering Rules

These rules are non-negotiable for every agent session in this repository.

## 1. Build Order
- Build **from the model outward**, not from the UI inward.
- Do not scaffold or wire frontend components to live predictions until the standalone inference pipeline returns verified JSON outputs on sample audio.
- Lock `backend/app/schemas/` (and OpenAPI types) before generating or parallelizing frontend API integration.

## 2. ML & Audio Invariants
- **Multi-label objective:** Always use `BCEWithLogitsLoss` (independent sigmoid probabilities per class), never single-label `CrossEntropyLoss`.
- **No PyTorch in production backend:** `backend/` MUST use `onnxruntime` for inference and MUST NOT import `torch` or `torchaudio`.
- **Single source of truth for DSP & classes:** Both ML training (`ml/`) and production inference (`ml/src/inference.py`, `backend/`) MUST load audio parameters from `shared/dsp_config.json` and class definitions from `shared/labels.json`.
- **Leakage-free dataset splits:** Always split train/val/test strictly grouped by `recording_id` (and `recordist` when available). Never randomly split overlapping 5-second windows from the same recording across splits.
- **Server-side spectrograms:** Generate Mel spectrogram PNGs on the backend rather than computing FFTs in the browser.

## 3. Data & Secret Hygiene
- Never commit `.env`, `.env.*` (except `.env.example`), API keys, `kaggle.json`, `*.pem`, `*.key`, raw audio (`ml/data/raw/`), processed chunks, or large model checkpoints.
- Only tiny test fixtures under `tests/fixtures/` (< 300 KB) may be explicitly tracked when needed for automated verification.
- Never place credentials or tokens in code, comments, logs, or commit messages.

## 4. Database & Feedback Design
- Keep `detections` (model-generated intervals tied to `model_version_id`) separate from `annotations` (human-in-the-loop `verified`, `corrected`, `rejected` actions).

## 5. Build Tracking & Git Discipline
- Update `TRACK_BUILD.md` after every completed milestone or daily session with exact files changed, decisions made, verification results, and next steps.
- Inspect `git status` and `git diff --cached` for secrets or large binary files before every commit and push.
