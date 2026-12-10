"""Shared pure-NumPy/SciPy log-Mel spectrogram computation and PNG rendering.

Used identically by PyTorch training (`ml/src/dataset.py`) and CPU ONNX inference
(`ml/src/inference.py` / `backend/`) so training and production features never drift.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from ml.src.config import DSPConfig


def _hz_to_mel_slaney(hz: np.ndarray | float) -> np.ndarray:
    """Convert frequency in Hz to Slaney Mel scale (matches librosa htk=False)."""
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    hz_arr = np.asarray(hz, dtype=np.float64)
    mels = (hz_arr - f_min) / f_sp
    if hz_arr.ndim == 0:
        if float(hz_arr) >= min_log_hz:
            return np.array(min_log_mel + np.log(float(hz_arr) / min_log_hz) / logstep)
        return mels
    high = hz_arr >= min_log_hz
    mels[high] = min_log_mel + np.log(hz_arr[high] / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    """Convert Slaney Mel scale back to Hz."""
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    mels_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_min + f_sp * mels_arr
    high = mels_arr >= min_log_mel
    freqs[high] = min_log_hz * np.exp(logstep * (mels_arr[high] - min_log_mel))
    return freqs


@lru_cache(maxsize=8)
def get_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: int,
    fmax: int,
) -> np.ndarray:
    """Create a cached Slaney-normalized Mel filterbank of shape `(n_mels, n_fft // 2 + 1)`."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)

    min_mel = float(_hz_to_mel_slaney(float(fmin)))
    max_mel = float(_hz_to_mel_slaney(float(fmax)))
    mel_points = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz_slaney(mel_points)

    f_diff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        enorm = 2.0 / (hz_points[i + 2] - hz_points[i])
        weights[i] = (np.maximum(0.0, np.minimum(lower, upper)) * enorm).astype(np.float32)

    return weights


def target_mel_frames(cfg: DSPConfig) -> int:
    """Return fixed number of Mel time frames for one `cfg.window_seconds` chunk."""
    return int(round(cfg.window_seconds * cfg.sample_rate / cfg.hop_length))


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    cfg: DSPConfig,
    *,
    fixed_frames: int | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Compute a 2D float32 log-Mel spectrogram `(n_mels, n_frames)` from 1D audio."""
    audio = np.asarray(waveform, dtype=np.float32)
    if fixed_frames is not None:
        expected_samples = int(round(cfg.window_seconds * cfg.sample_rate))
        if audio.size < expected_samples:
            audio = np.pad(audio, (0, expected_samples - audio.size))
        elif audio.size > expected_samples:
            audio = audio[:expected_samples]

    pad_len = cfg.n_fft // 2
    padded = np.pad(audio, (pad_len, pad_len), mode="reflect" if audio.size > pad_len else "constant")

    frames = np.lib.stride_tricks.sliding_window_view(padded, cfg.n_fft)[:: cfg.hop_length]
    window = np.hanning(cfg.win_length).astype(np.float32)
    if cfg.win_length < cfg.n_fft:
        pad_w = cfg.n_fft - cfg.win_length
        window = np.pad(window, (pad_w // 2, pad_w - pad_w // 2))

    windowed = frames * window[None, :]
    spectrum = np.fft.rfft(windowed, n=cfg.n_fft, axis=1)
    power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag).T  # (n_freqs, n_frames)

    mel_basis = get_mel_filterbank(
        sample_rate=cfg.sample_rate,
        n_fft=cfg.n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
    )
    mel_power = np.maximum(mel_basis @ power, 1e-10)
    log_mel = 10.0 * np.log10(mel_power)

    max_db = float(np.max(log_mel))
    log_mel = np.maximum(log_mel, max_db - cfg.top_db)

    if fixed_frames is not None:
        if log_mel.shape[1] < fixed_frames:
            pad_val = max_db - cfg.top_db
            log_mel = np.pad(
                log_mel,
                ((0, 0), (0, fixed_frames - log_mel.shape[1])),
                constant_values=pad_val,
            )
        elif log_mel.shape[1] > fixed_frames:
            log_mel = log_mel[:, :fixed_frames]

    if normalize:
        # Map [max_db - top_db, max_db] -> [0.0, 1.0]
        log_mel = (log_mel - (max_db - cfg.top_db)) / cfg.top_db
        log_mel = np.clip(log_mel, 0.0, 1.0)

    return log_mel.astype(np.float32, copy=False)


def _build_magma_lut() -> np.ndarray:
    """256-entry RGB lookup table approximating a high-contrast acoustic colormap."""
    anchors = np.array(
        [
            [0.0, 11, 15, 25],     # deep obsidian
            [0.25, 48, 22, 92],    # dark indigo
            [0.50, 138, 42, 128],  # plum magenta
            [0.75, 228, 98, 66],   # coral orange
            [1.0, 252, 245, 180],  # bright warm gold
        ],
        dtype=np.float32,
    )
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.interp(xs, anchors[:, 0], anchors[:, ch + 1]), 0, 255).astype(np.uint8)
    return lut


_MAGMA_LUT = _build_magma_lut()


def render_mel_spectrogram_png(
    waveform: np.ndarray,
    cfg: DSPConfig,
    output_path: Path,
    *,
    height_px: int = 256,
    max_width_px: int = 2000,
) -> tuple[int, int]:
    """Render a full-recording Mel spectrogram PNG without Matplotlib overhead.

    Returns `(width, height)` of the saved image.
    """
    mel_norm = compute_log_mel_spectrogram(waveform, cfg, fixed_frames=None, normalize=True)
    # Flip vertically so low frequencies appear at the bottom, high frequencies at the top.
    flipped = np.flipud(mel_norm)
    indices = np.clip((flipped * 255.0).astype(np.uint8), 0, 255)
    rgb = _MAGMA_LUT[indices]

    img = Image.fromarray(rgb, mode="RGB")
    target_w = max(320, min(max_width_px, img.width))
    if img.width != target_w or img.height != height_px:
        img = img.resize((target_w, height_px), resample=Image.Resampling.BILINEAR)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", optimize=True)
    return img.size
