"""Quality-assurance validator for processed BioSound AI dataset splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from ml.src.config import SpeciesCatalog, load_species_catalog
from ml.src.preprocessing import verify_no_leakage


def validate_splits(
    splits_dir: Path,
    *,
    catalog: SpeciesCatalog | None = None,
    verify_files: bool = True,
    min_val_samples_per_present_class: int = 1,
) -> dict[str, object]:
    """Validate `train.csv`, `val.csv`, `test.csv` for leakage, balance, and file integrity."""
    species_catalog = catalog or load_species_catalog()
    split_frames: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    warnings: list[str] = []

    for split_name in ("train", "val", "test"):
        csv_path = splits_dir / f"{split_name}.csv"
        if not csv_path.exists():
            errors.append(f"Missing split CSV: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            errors.append(f"Split CSV is empty: {csv_path}")
            continue
        df["split"] = split_name
        split_frames[split_name] = df

    if errors:
        return {"passed": False, "errors": errors, "warnings": warnings, "splits": {}}

    combined = pd.concat(list(split_frames.values()), ignore_index=True)

    # 1. Duplicate chunk ID check
    dup_chunks = combined["chunk_id"].duplicated().sum()
    if dup_chunks > 0:
        errors.append(f"Found {int(dup_chunks)} duplicate chunk_id entries across splits.")

    # 2. Recording & recordist leakage check
    try:
        verify_no_leakage(combined)
    except ValueError as exc:
        errors.append(str(exc))

    # 3. Class coverage & balance checks
    expected_codes = {c.ebird_code for c in species_catalog.classes}
    present_codes = set(combined["primary_label"].unique())
    missing_from_dataset = sorted(expected_codes - present_codes)
    if missing_from_dataset:
        warnings.append(
            f"{len(missing_from_dataset)} catalog classes have 0 recordings yet: {missing_from_dataset}"
        )

    for split_name in ("val", "test"):
        split_counts = split_frames[split_name]["primary_label"].value_counts().to_dict()
        for code in sorted(present_codes):
            cnt = split_counts.get(code, 0)
            if cnt < min_val_samples_per_present_class:
                warnings.append(
                    f"Class '{code}' has only {cnt} windows in '{split_name}' (target >= {min_val_samples_per_present_class})."
                )

    # 4. File existence check
    missing_files = 0
    if verify_files:
        path_col = (
            "chunk_path"
            if "chunk_path" in combined.columns and combined["chunk_path"].notna().all()
            and (combined["chunk_path"].astype(str).str.len() > 0).all()
            else "audio_path"
        )
        for p_str in combined[path_col].astype(str):
            if not Path(p_str).is_file():
                missing_files += 1
        if missing_files > 0:
            errors.append(f"{missing_files} referenced audio files in '{path_col}' do not exist.")

    split_summary = {
        name: {
            "windows": int(len(df)),
            "recordings": int(df["recording_id"].nunique()),
            "classes_present": int(df["primary_label"].nunique()),
            "mean_rms": round(float(df["rms_energy"].mean()), 5) if "rms_energy" in df.columns else None,
        }
        for name, df in split_frames.items()
    }

    report = {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "total_windows": int(len(combined)),
        "total_recordings": int(combined["recording_id"].nunique()),
        "classes_present": sorted(present_codes),
        "splits": split_summary,
    }
    (splits_dir / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate BioSound AI dataset splits.")
    parser.add_argument("--splits-dir", type=Path, required=True, help="Directory containing train/val/test.csv")
    parser.add_argument("--skip-file-check", action="store_true", help="Skip checking audio file paths on disk.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = validate_splits(args.splits_dir, verify_files=not args.skip_file_check)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
