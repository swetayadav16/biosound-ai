"""Lightweight audio loading and resampling utilities."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def _to_float32_mono(samples: np.ndarray, mono: bool = True) -> np.ndarray:
    """Convert PCM or floating audio arrays to float32 in [-1.0, 1.0]."""
    arr = np.asarray(samples)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        # Signed PCM centers at 0; unsigned 8-bit PCM centers at 128.
        if info.min == 0:
            arr = (arr.astype(np.float32) - 128.0) / 128.0
        else:
            scale = float(max(abs(info.min), abs(info.max)))
            arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        if mono:
            arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Unsupported audio array shape: {arr.shape}")

    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


def resample_audio(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio using polyphase filtering."""
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive: orig={orig_sr}, target={target_sr}")
    if orig_sr == target_sr or waveform.size == 0:
        return waveform.astype(np.float32, copy=False)

    divisor = math.gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    resampled = resample_poly(waveform, up=up, down=down).astype(np.float32, copy=False)
    return np.clip(resampled, -1.0, 1.0)


def load_audio(
    path: str | Path,
    target_sr: int = 32000,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 mono resampled to `target_sr`.

    Uses `soundfile` when installed (supporting WAV/FLAC/OGG/MP3), falls back to
    `librosa` if installed, and handles `.wav` via `scipy.io.wavfile` natively.
    """
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    samples: np.ndarray
    orig_sr: int

    try:
        import soundfile as sf  # type: ignore

        samples, orig_sr = sf.read(str(audio_path), always_2d=False, dtype="float32")
        samples = _to_float32_mono(samples, mono=mono)
    except ImportError:
        if audio_path.suffix.lower() == ".wav":
            orig_sr, raw = wavfile.read(str(audio_path))
            samples = _to_float32_mono(raw, mono=mono)
        else:
            try:
                import librosa  # type: ignore

                samples, orig_sr = librosa.load(str(audio_path), sr=None, mono=mono)
                samples = _to_float32_mono(samples, mono=mono)
            except ImportError as exc:
                raise RuntimeError(
                    f"Cannot decode {audio_path.suffix} without `soundfile` or `librosa` installed."
                ) from exc

    if orig_sr != target_sr:
        samples = resample_audio(samples, orig_sr=orig_sr, target_sr=target_sr)
        orig_sr = target_sr

    return samples, orig_sr
