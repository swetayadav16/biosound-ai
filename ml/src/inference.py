"""Standalone CPU ONNX inference engine for BioSound AI.

Zero PyTorch dependency: uses `onnxruntime`, NumPy/SciPy, and Pillow.
"""

from __future__ import annotations

import argparse
import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from ml.src.audio_io import load_audio
from ml.src.config import (
    REPO_ROOT,
    DSPConfig,
    SpeciesCatalog,
    load_dsp_config,
    load_species_catalog,
)
from ml.src.mel import compute_log_mel_spectrogram, render_mel_spectrogram_png, target_mel_frames


PredictorFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SlidingWindow:
    """One 5-second window slice along an audio recording."""

    index: int
    start_sec: float
    end_sec: float
    waveform: np.ndarray


def _probe_wav_metadata(audio_path: Path) -> dict[str, Any]:
    """Read native WAV header metadata when available without extra dependencies."""
    if audio_path.suffix.lower() != ".wav":
        return {"native_sample_rate": None, "channels": None, "sample_width_bytes": None}
    try:
        with wave.open(str(audio_path), "rb") as wf:
            return {
                "native_sample_rate": int(wf.getframerate()),
                "channels": int(wf.getnchannels()),
                "sample_width_bytes": int(wf.getsampwidth()),
            }
    except wave.Error:
        return {"native_sample_rate": None, "channels": None, "sample_width_bytes": None}


def slice_sliding_windows(
    waveform: np.ndarray,
    sr: int,
    cfg: DSPConfig,
) -> list[SlidingWindow]:
    """Slice audio into overlapping `cfg.window_seconds` windows with `cfg.inference_hop_seconds` hop."""
    audio = np.asarray(waveform, dtype=np.float32)
    win_samples = int(round(cfg.window_seconds * sr))
    hop_samples = max(1, int(round(cfg.inference_hop_seconds * sr)))

    if audio.size == 0:
        return []

    if audio.size <= win_samples:
        padded = np.pad(audio, (0, win_samples - audio.size))
        duration = round(audio.size / float(sr), 3)
        return [
            SlidingWindow(
                index=0,
                start_sec=0.0,
                end_sec=max(duration, 0.1),
                waveform=padded,
            )
        ]

    starts = list(range(0, audio.size - win_samples + 1, hop_samples))
    last_possible = audio.size - win_samples
    # Cover trailing audio if >= 0.25s remains past the final scheduled window.
    if (audio.size - (starts[-1] + win_samples)) >= int(round(0.25 * sr)) and starts[-1] != last_possible:
        starts.append(last_possible)

    windows: list[SlidingWindow] = []
    for idx, start in enumerate(starts):
        chunk = audio[start : start + win_samples]
        start_sec = round(start / float(sr), 3)
        end_sec = round((start + chunk.size) / float(sr), 3)
        windows.append(
            SlidingWindow(
                index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                waveform=chunk,
            )
        )
    return windows


class ONNXPredictor:
    """CPU ONNX Runtime wrapper for BioSound AI multi-label inference."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        import onnxruntime as ort  # type: ignore

        self.model_path = model_path
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        meta_path = model_path.with_suffix(".meta.json")
        self.meta: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        )
        self.output_activation = str(self.meta.get("output_activation", "sigmoid")).lower()

    def __call__(self, batch_mels: np.ndarray, batch_size: int = 16) -> np.ndarray:
        """Run batched inference over `(N, 1, n_mels, n_frames)` returning probabilities `(N, C)`."""
        if batch_mels.shape[0] == 0:
            return np.zeros((0, 0), dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, batch_mels.shape[0], batch_size):
            batch = batch_mels[start : start + batch_size].astype(np.float32, copy=False)
            raw = self.session.run([self.output_name], {self.input_name: batch})[0]
            if self.output_activation == "logits":
                raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -40.0, 40.0)))
            outputs.append(raw.astype(np.float32, copy=False))
        return np.concatenate(outputs, axis=0)


def merge_window_detections(
    windows: list[SlidingWindow],
    probs: np.ndarray,
    catalog: SpeciesCatalog,
    *,
    threshold: float = 0.4,
    merge_gap_sec: float = 0.5,
    noise_dominance_margin: float = 0.25,
) -> list[dict[str, Any]]:
    """Filter background-dominated windows and merge consecutive detections per species."""
    if not windows or probs.size == 0:
        return []

    bg_info = catalog.by_code.get(catalog.background_label)
    bg_index = bg_info.index if bg_info is not None else None
    detections: list[dict[str, Any]] = []

    for sp in catalog.bird_classes:
        active_hits: list[tuple[float, float, float]] = []
        for w_idx, win in enumerate(windows):
            p = float(probs[w_idx, sp.index])
            if p < threshold:
                continue
            if bg_index is not None:
                bg_p = float(probs[w_idx, bg_index])
                # Suppress borderline detections when background_noise strongly dominates.
                if p < (threshold + 0.1) and (bg_p - p) > noise_dominance_margin:
                    continue
            active_hits.append((win.start_sec, win.end_sec, p))

        if not active_hits:
            continue

        active_hits.sort(key=lambda item: item[0])
        merged_groups: list[list[tuple[float, float, float]]] = [[active_hits[0]]]
        for hit in active_hits[1:]:
            prev_end = merged_groups[-1][-1][1]
            if hit[0] <= prev_end + merge_gap_sec:
                merged_groups[-1].append(hit)
            else:
                merged_groups.append([hit])

        for grp in merged_groups:
            start_sec = round(min(item[0] for item in grp), 3)
            end_sec = round(max(item[1] for item in grp), 3)
            scores = [item[2] for item in grp]
            detections.append(
                {
                    "species_index": sp.index,
                    "ebird_code": sp.ebird_code,
                    "common_name": sp.common_name,
                    "scientific_name": sp.scientific_name,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "confidence": round(float(max(scores)), 4),
                    "mean_confidence": round(float(np.mean(scores)), 4),
                    "window_count": len(grp),
                }
            )

    detections.sort(key=lambda d: (-float(d["confidence"]), float(d["start_sec"])))
    return detections


def summarize_species(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate merged interval detections into a ranked per-species summary."""
    by_code: dict[str, dict[str, Any]] = {}
    for det in detections:
        code = str(det["ebird_code"])
        duration = max(0.0, float(det["end_sec"]) - float(det["start_sec"]))
        if code not in by_code:
            by_code[code] = {
                "ebird_code": code,
                "common_name": det["common_name"],
                "scientific_name": det["scientific_name"],
                "max_confidence": float(det["confidence"]),
                "detection_count": 1,
                "total_active_sec": round(duration, 3),
            }
        else:
            entry = by_code[code]
            entry["max_confidence"] = max(float(entry["max_confidence"]), float(det["confidence"]))
            entry["detection_count"] = int(entry["detection_count"]) + 1
            entry["total_active_sec"] = round(float(entry["total_active_sec"]) + duration, 3)

    summary = list(by_code.values())
    summary.sort(key=lambda s: -float(s["max_confidence"]))
    return summary


def run_inference(
    audio_path: Path,
    *,
    model_path: Path | None = None,
    predictor: PredictorFn | None = None,
    spectrogram_path: Path | None = None,
    threshold: float | None = None,
    merge_gap_sec: float = 0.5,
    cfg: DSPConfig | None = None,
    catalog: SpeciesCatalog | None = None,
) -> dict[str, Any]:
    """Run sliding-window inference and spectrogram rendering on a `.wav`/`.mp3`/`.ogg` file."""
    dsp = cfg or load_dsp_config()
    species_catalog = catalog or load_species_catalog()
    conf_threshold = dsp.default_confidence_threshold if threshold is None else float(threshold)

    if predictor is None:
        resolved_model = model_path or (REPO_ROOT / "ml" / "checkpoints" / "biosound_v2.onnx")
        predictor = ONNXPredictor(resolved_model)
        model_version = getattr(predictor, "meta", {}).get("run_name", resolved_model.stem)
    else:
        model_version = model_path.stem if model_path else "custom_predictor"

    waveform, sr = load_audio(audio_path, target_sr=dsp.sample_rate, mono=dsp.mono)
    duration_sec = round(waveform.size / float(sr), 3) if sr > 0 else 0.0
    native_meta = _probe_wav_metadata(audio_path)

    windows = slice_sliding_windows(waveform, sr=sr, cfg=dsp)
    fixed_frames = target_mel_frames(dsp)

    if windows:
        mels = np.stack(
            [
                compute_log_mel_spectrogram(w.waveform, dsp, fixed_frames=fixed_frames, normalize=True)[
                    None, :, :
                ]
                for w in windows
            ],
            axis=0,
        ).astype(np.float32)
        probs = np.asarray(predictor(mels), dtype=np.float32)
    else:
        probs = np.zeros((0, species_catalog.num_classes), dtype=np.float32)

    detections = merge_window_detections(
        windows,
        probs,
        species_catalog,
        threshold=conf_threshold,
        merge_gap_sec=merge_gap_sec,
    )

    bg_info = species_catalog.by_code.get(species_catalog.background_label)
    ambient_noise_score = (
        round(float(np.mean(probs[:, bg_info.index])), 4)
        if (bg_info is not None and probs.shape[0] > 0)
        else 0.0
    )

    spec_info: dict[str, Any] | None = None
    if spectrogram_path is not None:
        w_px, h_px = render_mel_spectrogram_png(waveform, dsp, spectrogram_path)
        spec_info = {
            "path": str(spectrogram_path),
            "width_px": w_px,
            "height_px": h_px,
        }

    return {
        "audio_metadata": {
            "filename": audio_path.name,
            "duration_sec": duration_sec,
            "processed_sample_rate": sr,
            "native_sample_rate": native_meta["native_sample_rate"],
            "channels": native_meta["channels"],
        },
        "model_version": model_version,
        "threshold": conf_threshold,
        "window_count": len(windows),
        "ambient_noise_score": ambient_noise_score,
        "detections": detections,
        "species_summary": summarize_species(detections),
        "spectrogram": spec_info,
    }


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run standalone ONNX audio inference on a bird recording.")
    parser.add_argument("--audio", type=Path, required=True, help="Path to input .wav/.mp3/.ogg file.")
    parser.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "ml" / "checkpoints" / "biosound_v2.onnx",
        help="Path to exported ONNX model.",
    )
    parser.add_argument(
        "--spectrogram-out",
        type=Path,
        default=None,
        help="Optional output path for rendered Mel spectrogram PNG.",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Detection confidence threshold.")
    parser.add_argument("--merge-gap", type=float, default=0.5, help="Max gap (s) to merge consecutive calls.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = run_inference(
        args.audio,
        model_path=args.model,
        spectrogram_path=args.spectrogram_out,
        threshold=args.threshold,
        merge_gap_sec=args.merge_gap,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
