"""End-to-end Day 2 dataset preparation orchestrator.

Combines BirdCLEF 2024, Xeno-canto API v3, and ESC-50 background clips,
cleans metadata, slices RMS-active 5-second windows, builds leakage-free
train/val/test splits, and runs QA validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from ml.src.config import REPO_ROOT, DSPConfig, SpeciesCatalog, load_dsp_config, load_species_catalog
from ml.src.download_data import (
    clean_raw_metadata,
    download_esc50,
    download_xenocanto_species,
    prepare_birdclef_subset,
    prepare_esc50_background,
)
from ml.src.env_loader import load_env_file
from ml.src.preprocessing import build_manifest_and_splits
from ml.src.validate_dataset import validate_splits


def run_day2_pipeline(
    *,
    output_dir: Path,
    birdclef_dir: Path | None = None,
    esc50_dir: Path | None = None,
    download_esc50_archive: bool = False,
    fetch_xenocanto: bool = False,
    raw_dir: Path | None = None,
    max_birdclef_per_species: int = 120,
    max_xc_per_species: int = 40,
    max_esc50: int = 150,
    export_chunks: bool = True,
    cfg: DSPConfig | None = None,
    catalog: SpeciesCatalog | None = None,
) -> dict[str, object]:
    """Execute the full Day 2 download -> clean -> slice -> split -> QA flow."""
    load_env_file()
    dsp = cfg or load_dsp_config()
    species_catalog = catalog or load_species_catalog()

    raw_base = raw_dir or (REPO_ROOT / "ml" / "data" / "raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    if birdclef_dir is not None:
        frames.append(
            prepare_birdclef_subset(
                birdclef_dir,
                catalog=species_catalog,
                max_per_species=max_birdclef_per_species,
            )
        )

    resolved_esc50 = esc50_dir
    if download_esc50_archive and resolved_esc50 is None:
        resolved_esc50 = download_esc50(raw_base / "esc50")
    if resolved_esc50 is not None:
        frames.append(
            prepare_esc50_background(
                resolved_esc50,
                max_clips=max_esc50,
                background_label=species_catalog.background_label,
            )
        )

    if fetch_xenocanto:
        frames.append(
            download_xenocanto_species(
                raw_base / "xenocanto",
                catalog=species_catalog,
                max_per_species=max_xc_per_species,
            )
        )

    if not frames:
        raise ValueError(
            "At least one dataset source is required (birdclef_dir, esc50_dir/download_esc50_archive, or fetch_xenocanto)."
        )

    raw_df = clean_raw_metadata(pd.concat(frames, ignore_index=True))
    raw_csv = output_dir / "raw_metadata.csv"
    raw_df.to_csv(raw_csv, index=False)

    chunks_dir = (output_dir / "chunks") if export_chunks else None
    manifest_summary = build_manifest_and_splits(
        metadata_csv=raw_csv,
        output_dir=output_dir,
        cfg=dsp,
        catalog=species_catalog,
        export_chunks_dir=chunks_dir,
    )
    qa_report = validate_splits(
        splits_dir=output_dir / "splits",
        catalog=species_catalog,
        verify_files=True,
    )
    return {
        "raw_recordings": int(len(raw_df)),
        "manifest_summary": manifest_summary,
        "qa_report": qa_report,
    }


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run full Day 2 dataset preparation and QA.")
    parser.add_argument("--birdclef-dir", type=Path, default=None, help="Path to BirdCLEF 2024 root.")
    parser.add_argument("--esc50-dir", type=Path, default=None, help="Path to extracted ESC-50 root.")
    parser.add_argument("--download-esc50", action="store_true", help="Auto-download ESC-50 archive.")
    parser.add_argument("--fetch-xenocanto", action="store_true", help="Fetch Xeno-canto v3 supplement.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "raw",
        help="Root directory for downloaded raw datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "processed",
        help="Output directory for manifests, chunks, and splits.",
    )
    parser.add_argument("--max-birdclef-per-species", type=int, default=120)
    parser.add_argument("--max-xc-per-species", type=int, default=40)
    parser.add_argument("--max-esc50", type=int, default=150)
    parser.add_argument(
        "--no-export-chunks",
        action="store_true",
        help="Skip writing fixed 5s 32 kHz WAV chunks (store source timestamps only).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = run_day2_pipeline(
        output_dir=args.output_dir,
        birdclef_dir=args.birdclef_dir,
        esc50_dir=args.esc50_dir,
        download_esc50_archive=args.download_esc50,
        fetch_xenocanto=args.fetch_xenocanto,
        raw_dir=args.raw_dir,
        max_birdclef_per_species=args.max_birdclef_per_species,
        max_xc_per_species=args.max_xc_per_species,
        max_esc50=args.max_esc50,
        export_chunks=not args.no_export_chunks,
    )
    print(json.dumps(result, indent=2))
    if not result["qa_report"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
