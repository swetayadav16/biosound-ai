"""PyTorch Dataset, SpecAugment, and Mixup utilities for multi-label bioacoustics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ml.src.audio_io import load_audio
from ml.src.config import DSPConfig, SpeciesCatalog, load_dsp_config, load_species_catalog
from ml.src.mel import compute_log_mel_spectrogram, target_mel_frames


def encode_multilabel_target(
    primary_label: str,
    secondary_labels_raw: object,
    catalog: SpeciesCatalog,
) -> np.ndarray:
    """Build a multi-hot float32 target vector `(num_classes,)` for `BCEWithLogitsLoss`."""
    target = np.zeros(catalog.num_classes, dtype=np.float32)
    primary_code = catalog.resolve_label(str(primary_label))
    if primary_code is not None:
        target[catalog.label_to_index(primary_code)] = 1.0

    if secondary_labels_raw is not None and not (
        isinstance(secondary_labels_raw, float) and np.isnan(secondary_labels_raw)
    ):
        text = str(secondary_labels_raw).strip()
        if text and text not in {"[]", "nan", "None"}:
            try:
                parsed = json.loads(text)
                items = parsed if isinstance(parsed, list) else [str(parsed)]
            except json.JSONDecodeError:
                cleaned = text.strip("[]").replace("'", "").replace('"', "")
                items = [t.strip() for t in cleaned.split(",") if t.strip()]
            for item in items:
                code = catalog.resolve_label(str(item))
                if code is not None:
                    target[catalog.label_to_index(code)] = 1.0
    return target


def apply_spec_augment(
    spec: torch.Tensor,
    *,
    freq_mask_param: int = 16,
    time_mask_param: int = 40,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Apply SpecAugment frequency and time masking to a `(1, F, T)` spectrogram tensor."""
    gen = rng or np.random.default_rng()
    out = spec.clone()
    _, n_freq, n_time = out.shape

    for _ in range(num_freq_masks):
        f = int(gen.integers(0, min(freq_mask_param, n_freq) + 1))
        if f > 0 and n_freq > f:
            f0 = int(gen.integers(0, n_freq - f + 1))
            out[:, f0 : f0 + f, :] = 0.0

    for _ in range(num_time_masks):
        t = int(gen.integers(0, min(time_mask_param, n_time) + 1))
        if t > 0 and n_time > t:
            t0 = int(gen.integers(0, n_time - t + 1))
            out[:, :, t0 : t0 + t] = 0.0

    return out


def mixup_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply batch-level Mixup augmentation for multi-label sigmoid training."""
    if alpha <= 0.0 or x.size(0) < 2:
        return x, y
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[perm]
    mixed_y = lam * y + (1.0 - lam) * y[perm]
    return mixed_x, mixed_y


class BioSoundDataset(Dataset):
    """PyTorch Dataset returning `(log_mel_tensor, multi_hot_target)` for each 5s window."""

    def __init__(
        self,
        csv_path: Path,
        *,
        cfg: DSPConfig | None = None,
        catalog: SpeciesCatalog | None = None,
        augment: bool = False,
    ) -> None:
        self.df = pd.read_csv(csv_path)
        self.cfg = cfg or load_dsp_config()
        self.catalog = catalog or load_species_catalog()
        self.augment = augment
        self.fixed_frames = target_mel_frames(self.cfg)
        self._rng = np.random.default_rng(self.cfg.random_seed)

    def __len__(self) -> int:
        return len(self.df)

    def _load_window_waveform(self, row: pd.Series) -> np.ndarray:
        chunk_raw = row.get("chunk_path", "")
        if isinstance(chunk_raw, str) and chunk_raw.strip():
            chunk_path = Path(chunk_raw)
            if chunk_path.exists():
                audio, _ = load_audio(chunk_path, target_sr=self.cfg.sample_rate, mono=self.cfg.mono)
                return audio

        audio, sr = load_audio(Path(str(row["audio_path"])), target_sr=self.cfg.sample_rate, mono=self.cfg.mono)
        start_idx = max(0, int(round(float(row.get("start_sec", 0.0)) * sr)))
        end_idx = start_idx + self.cfg.window_samples
        return audio[start_idx:end_idx]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        waveform = self._load_window_waveform(row)

        if self.augment:
            # Subtle random amplitude gain jitter (+/- 3 dB) during training.
            gain = float(self._rng.uniform(0.7, 1.3))
            waveform = np.clip(waveform * gain, -1.0, 1.0).astype(np.float32)

        mel = compute_log_mel_spectrogram(
            waveform,
            self.cfg,
            fixed_frames=self.fixed_frames,
            normalize=True,
        )
        tensor = torch.from_numpy(mel).unsqueeze(0)  # (1, n_mels, n_frames)
        if self.augment:
            tensor = apply_spec_augment(tensor, rng=self._rng)

        target = encode_multilabel_target(
            str(row["primary_label"]),
            row.get("secondary_labels", "[]"),
            self.catalog,
        )
        return tensor, torch.from_numpy(target)
