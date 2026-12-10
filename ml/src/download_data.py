"""Dataset acquisition & metadata normalization for BirdCLEF 2024, Xeno-canto v3, and ESC-50."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from ml.src.config import REPO_ROOT, SpeciesCatalog, load_species_catalog

XC_API_V3_URL = "https://xeno-canto.org/api/3/recordings"
DEFAULT_ESC50_BACKGROUND_CATEGORIES = frozenset(
    {
        "rain",
        "wind",
        "thunderstorm",
        "sea_waves",
        "water_drops",
        "engine",
        "car_horn",
        "siren",
        "airplane",
        "train",
        "dog",
        "footsteps",
        "church_bells",
        "chainsaw",
        "hand_saw",
    }
)


def prepare_birdclef_subset(
    birdclef_dir: Path,
    catalog: SpeciesCatalog | None = None,
    *,
    max_per_species: int = 120,
) -> pd.DataFrame:
    """Filter BirdCLEF 2024 `train_metadata.csv` to the target 15 Indian species."""
    species_catalog = catalog or load_species_catalog()
    meta_path = birdclef_dir / "train_metadata.csv"
    audio_root = birdclef_dir / "train_audio"
    if not meta_path.exists():
        raise FileNotFoundError(f"BirdCLEF metadata not found: {meta_path}")

    df = pd.read_csv(meta_path)
    target_codes = {c.ebird_code for c in species_catalog.bird_classes}
    df = df[df["primary_label"].isin(target_codes)].copy()

    if "rating" in df.columns:
        df = df.sort_values(by=["rating"], ascending=False, na_position="last")

    df = df.groupby("primary_label", group_keys=False).head(max_per_species).reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        filename = str(getattr(row, "filename"))
        rec_id = Path(filename).stem
        recordist = getattr(row, "author", "") if hasattr(row, "author") else ""
        sec = getattr(row, "secondary_labels", "[]") if hasattr(row, "secondary_labels") else "[]"
        rows.append(
            {
                "recording_id": f"bc24_{rec_id}",
                "primary_label": str(getattr(row, "primary_label")),
                "secondary_labels": sec,
                "recordist": "" if pd.isna(recordist) else str(recordist).strip(),
                "source": "birdclef2024",
                "audio_path": str((audio_root / filename).resolve()),
            }
        )
    return pd.DataFrame(rows)


def prepare_esc50_background(
    esc50_dir: Path,
    *,
    categories: frozenset[str] = DEFAULT_ESC50_BACKGROUND_CATEGORIES,
    max_clips: int = 150,
    background_label: str = "background_noise",
) -> pd.DataFrame:
    """Extract non-bird ambient clips from ESC-50 as the `background_noise` class."""
    meta_path = esc50_dir / "meta" / "esc50.csv"
    audio_root = esc50_dir / "audio"
    if not meta_path.exists():
        raise FileNotFoundError(f"ESC-50 metadata not found: {meta_path}")

    df = pd.read_csv(meta_path)
    df = df[df["category"].isin(categories)].head(max_clips).reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        filename = str(getattr(row, "filename"))
        src_file = getattr(row, "src_file", Path(filename).stem)
        rows.append(
            {
                "recording_id": f"esc50_{Path(filename).stem}",
                "primary_label": background_label,
                "secondary_labels": "[]",
                # Group ESC-50 clips from the same Freesound source ID together.
                "recordist": f"esc50_src_{src_file}",
                "source": "esc50",
                "audio_path": str((audio_root / filename).resolve()),
            }
        )
    return pd.DataFrame(rows)


def download_xenocanto_species(
    output_dir: Path,
    catalog: SpeciesCatalog | None = None,
    *,
    api_key: str | None = None,
    contact_email: str | None = None,
    max_per_species: int = 40,
    qualities: tuple[str, ...] = ("A", "B"),
    min_len_sec: int = 5,
    max_len_sec: int = 30,
    request_delay_sec: float = 0.5,
) -> pd.DataFrame:
    """Fetch India/regional bird recordings via Xeno-canto API v3 using env credentials."""
    key = api_key or os.environ.get("XENO_CANTO_API_KEY", "").strip()
    email = contact_email or os.environ.get("XENO_CANTO_CONTACT_EMAIL", "").strip()
    if not key:
        raise RuntimeError(
            "XENO_CANTO_API_KEY is required in the environment (never hardcode keys in source)."
        )

    user_agent = f"BioSoundAI/1.0 ({email or 'contact-unset'})"
    headers = {"User-Agent": user_agent}

    species_catalog = catalog or load_species_catalog()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    session = requests.Session()
    session.headers.update(headers)

    for sp in species_catalog.bird_classes:
        if not sp.xc_query:
            continue
        sp_dir = output_dir / sp.ebird_code
        sp_dir.mkdir(parents=True, exist_ok=True)

        collected = 0
        for q in qualities:
            if collected >= max_per_species:
                break
            query = f'"{sp.xc_query}" q:{q} len:{min_len_sec}-{max_len_sec}'
            resp = session.get(
                XC_API_V3_URL,
                params={"query": query, "key": key, "per_page": 100},
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
            recordings = payload.get("recordings", [])

            for rec in recordings:
                if collected >= max_per_species:
                    break
                xc_id = str(rec.get("id", "")).strip()
                file_url = str(rec.get("file", "")).strip()
                if not xc_id or not file_url:
                    continue
                if file_url.startswith("//"):
                    file_url = f"https:{file_url}"

                ext = Path(str(rec.get("file-name", "audio.mp3"))).suffix or ".mp3"
                dest_path = sp_dir / f"xc_{xc_id}{ext}"
                if not dest_path.exists():
                    audio_resp = session.get(file_url, timeout=60)
                    audio_resp.raise_for_status()
                    dest_path.write_bytes(audio_resp.content)
                    time.sleep(request_delay_sec)

                rows.append(
                    {
                        "recording_id": f"xc_{xc_id}",
                        "primary_label": sp.ebird_code,
                        "secondary_labels": "[]",
                        "recordist": str(rec.get("rec", "")).strip(),
                        "source": "xenocanto_v3",
                        "audio_path": str(dest_path.resolve()),
                    }
                )
                collected += 1

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified raw metadata CSV from dataset sources.")
    parser.add_argument("--birdclef-dir", type=Path, default=None, help="Path to BirdCLEF 2024 root.")
    parser.add_argument("--esc50-dir", type=Path, default=None, help="Path to ESC-50 root.")
    parser.add_argument("--fetch-xenocanto", action="store_true", help="Download Xeno-canto v3 supplement.")
    parser.add_argument(
        "--xc-dir",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "raw" / "xenocanto",
        help="Destination folder for Xeno-canto audio.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "processed" / "raw_metadata.csv",
        help="Output unified raw metadata CSV.",
    )
    parser.add_argument("--max-birdclef-per-species", type=int, default=120)
    parser.add_argument("--max-xc-per-species", type=int, default=40)
    parser.add_argument("--max-esc50", type=int, default=150)
    args = parser.parse_args()

    frames: list[pd.DataFrame] = []
    if args.birdclef_dir is not None:
        frames.append(prepare_birdclef_subset(args.birdclef_dir, max_per_species=args.max_birdclef_per_species))
    if args.esc50_dir is not None:
        frames.append(prepare_esc50_background(args.esc50_dir, max_clips=args.max_esc50))
    if args.fetch_xenocanto:
        frames.append(
            download_xenocanto_species(args.xc_dir, max_per_species=args.max_xc_per_species)
        )

    if not frames:
        raise SystemExit("Provide at least one source (--birdclef-dir, --esc50-dir, or --fetch-xenocanto).")

    combined = pd.concat(frames, ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(combined)} recordings to {args.out_csv}")


if __name__ == "__main__":
    main()
