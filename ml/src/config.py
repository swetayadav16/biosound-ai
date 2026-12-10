"""Shared configuration loaders for BioSound AI ML pipelines."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = REPO_ROOT / "shared"


@dataclass(frozen=True)
class SpeciesInfo:
    """Canonical metadata for a single output class."""

    index: int
    ebird_code: str
    common_name: str
    scientific_name: str
    is_bird: bool
    sources: tuple[str, ...]
    xc_query: str | None


@dataclass(frozen=True)
class DSPConfig:
    """Audio and spectrogram parameters shared between training and inference."""

    sample_rate: int
    mono: bool
    window_seconds: float
    inference_hop_seconds: float
    n_fft: int
    win_length: int
    hop_length: int
    n_mels: int
    fmin: int
    fmax: int
    top_db: float
    rms_frame_length: int
    rms_hop_length: int
    min_active_rms: float
    peak_window_min_separation_seconds: float
    max_windows_per_recording: int
    split_ratios: dict[str, float]
    random_seed: int
    default_confidence_threshold: float

    @property
    def window_samples(self) -> int:
        return int(round(self.sample_rate * self.window_seconds))

    @property
    def inference_hop_samples(self) -> int:
        return int(round(self.sample_rate * self.inference_hop_seconds))


class SpeciesCatalog:
    """Lookup helper over `shared/labels.json`."""

    def __init__(self, classes: list[SpeciesInfo], background_label: str) -> None:
        self.classes = sorted(classes, key=lambda c: c.index)
        self.background_label = background_label
        self.by_code: dict[str, SpeciesInfo] = {c.ebird_code: c for c in self.classes}
        self.by_scientific: dict[str, SpeciesInfo] = {
            c.scientific_name.lower(): c for c in self.classes
        }

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def bird_classes(self) -> list[SpeciesInfo]:
        return [c for c in self.classes if c.is_bird]

    def resolve_label(self, raw_label: str) -> str | None:
        """Map an eBird code or scientific name to a canonical `ebird_code`."""
        cleaned = raw_label.strip()
        if cleaned in self.by_code:
            return cleaned
        sci_match = self.by_scientific.get(cleaned.lower())
        return sci_match.ebird_code if sci_match else None

    def label_to_index(self, ebird_code: str) -> int:
        return self.by_code[ebird_code].index


def load_dsp_config(path: Path | None = None) -> DSPConfig:
    """Load `shared/dsp_config.json` into a validated `DSPConfig`."""
    config_path = path or (SHARED_DIR / "dsp_config.json")
    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    return DSPConfig(
        sample_rate=int(raw["sample_rate"]),
        mono=bool(raw["mono"]),
        window_seconds=float(raw["window_seconds"]),
        inference_hop_seconds=float(raw["inference_hop_seconds"]),
        n_fft=int(raw["n_fft"]),
        win_length=int(raw["win_length"]),
        hop_length=int(raw["hop_length"]),
        n_mels=int(raw["n_mels"]),
        fmin=int(raw["fmin"]),
        fmax=int(raw["fmax"]),
        top_db=float(raw["top_db"]),
        rms_frame_length=int(raw["rms_frame_length"]),
        rms_hop_length=int(raw["rms_hop_length"]),
        min_active_rms=float(raw["min_active_rms"]),
        peak_window_min_separation_seconds=float(raw["peak_window_min_separation_seconds"]),
        max_windows_per_recording=int(raw["max_windows_per_recording"]),
        split_ratios={k: float(v) for k, v in raw["split_ratios"].items()},
        random_seed=int(raw["random_seed"]),
        default_confidence_threshold=float(raw["default_confidence_threshold"]),
    )


def load_species_catalog(path: Path | None = None) -> SpeciesCatalog:
    """Load `shared/labels.json` into a `SpeciesCatalog`."""
    labels_path = path or (SHARED_DIR / "labels.json")
    raw: dict[str, Any] = json.loads(labels_path.read_text(encoding="utf-8"))
    classes = [
        SpeciesInfo(
            index=int(item["index"]),
            ebird_code=str(item["ebird_code"]),
            common_name=str(item["common_name"]),
            scientific_name=str(item["scientific_name"]),
            is_bird=bool(item["is_bird"]),
            sources=tuple(str(s) for s in item["sources"]),
            xc_query=str(item["xc_query"]) if item.get("xc_query") else None,
        )
        for item in raw["classes"]
    ]
    return SpeciesCatalog(classes=classes, background_label=str(raw["background_label"]))
