"""Audio RMS peak windowing and leakage-free grouped dataset splits."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.io import wavfile

from ml.src.audio_io import load_audio
from ml.src.config import (
    DSPConfig,
    SpeciesCatalog,
    load_dsp_config,
    load_species_catalog,
)

UNKNOWN_RECORDIST_TOKENS = frozenset({"", "unknown", "na", "n/a", "none", "anonymous", "nan"})


@dataclass(frozen=True)
class WindowSlice:
    """A selected 5-second active audio window within a recording."""

    start_sec: float
    end_sec: float
    rms_energy: float


def compute_rms_envelope(
    waveform: np.ndarray,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute frame-level RMS energy for a 1D float waveform."""
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    if audio.size < frame_length:
        padded = np.pad(audio, (0, frame_length - audio.size))
        return np.array([float(np.sqrt(np.mean(padded * padded)))], dtype=np.float32)

    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_length)[::hop_length]
    return np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float32)).astype(np.float32)


def select_active_windows(
    waveform: np.ndarray,
    sr: int,
    cfg: DSPConfig,
    *,
    grid_step_seconds: float = 0.5,
    allow_quiet_fallback: bool = True,
) -> list[WindowSlice]:
    """Select up to `cfg.max_windows_per_recording` highest-RMS active windows.

    Avoids the weak-label empty-chunk trap by ranking 5-second windows by exact
    RMS energy and enforcing a minimum temporal separation between chosen windows.
    """
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.size == 0 or sr <= 0:
        return []

    win_samples = int(round(sr * cfg.window_seconds))
    if win_samples <= 0:
        raise ValueError("window_seconds must produce at least 1 sample.")

    if audio.size <= win_samples:
        padded = np.pad(audio, (0, win_samples - audio.size))
        rms = float(np.sqrt(np.mean(padded * padded)))
        if rms <= 1e-6:
            return []
        if rms < cfg.min_active_rms and not allow_quiet_fallback:
            return []
        return [WindowSlice(start_sec=0.0, end_sec=cfg.window_seconds, rms_energy=rms)]

    # Exact O(N) sliding window RMS using cumulative sum of squares.
    sq = np.square(audio, dtype=np.float64)
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    step_samples = max(1, int(round(sr * grid_step_seconds)))

    starts = list(range(0, audio.size - win_samples + 1, step_samples))
    last_start = audio.size - win_samples
    if starts[-1] != last_start:
        starts.append(last_start)

    candidates: list[tuple[float, int]] = []
    for start in starts:
        window_energy = (csum[start + win_samples] - csum[start]) / float(win_samples)
        rms = float(np.sqrt(max(0.0, window_energy)))
        candidates.append((rms, start))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    min_sep_samples = int(round(sr * cfg.peak_window_min_separation_seconds))

    selected: list[WindowSlice] = []
    for rms, start in candidates:
        if rms < cfg.min_active_rms:
            break
        if any(abs(start - int(round(w.start_sec * sr))) < min_sep_samples for w in selected):
            continue
        start_sec = round(start / float(sr), 3)
        end_sec = round(start_sec + cfg.window_seconds, 3)
        selected.append(WindowSlice(start_sec=start_sec, end_sec=end_sec, rms_energy=round(rms, 6)))
        if len(selected) >= cfg.max_windows_per_recording:
            break

    if not selected and allow_quiet_fallback and candidates:
        best_rms, best_start = candidates[0]
        if best_rms > 1e-5:
            start_sec = round(best_start / float(sr), 3)
            end_sec = round(start_sec + cfg.window_seconds, 3)
            selected.append(
                WindowSlice(start_sec=start_sec, end_sec=end_sec, rms_energy=round(best_rms, 6))
            )

    selected.sort(key=lambda w: w.start_sec)
    return selected


def _normalize_recordist(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower()
    return None if text in UNKNOWN_RECORDIST_TOKENS else text


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def compute_leakage_groups(df: pd.DataFrame) -> pd.Series:
    """Assign each row a group ID connecting shared `recording_id` and known `recordist`."""
    if "recording_id" not in df.columns:
        raise ValueError("DataFrame must contain a `recording_id` column.")

    n = len(df)
    uf = _UnionFind(n)
    seen_rec: dict[str, int] = {}
    seen_recordist: dict[str, int] = {}

    has_recordist = "recordist" in df.columns
    for idx, row in enumerate(df.itertuples(index=False)):
        rec_id = str(getattr(row, "recording_id")).strip()
        if rec_id in seen_rec:
            uf.union(idx, seen_rec[rec_id])
        else:
            seen_rec[rec_id] = idx

        if has_recordist:
            rec_person = _normalize_recordist(getattr(row, "recordist"))
            if rec_person is not None:
                if rec_person in seen_recordist:
                    uf.union(idx, seen_recordist[rec_person])
                else:
                    seen_recordist[rec_person] = idx

    roots = [f"grp_{uf.find(i)}" for i in range(n)]
    return pd.Series(roots, index=df.index, dtype="object")


def assign_grouped_splits(
    df: pd.DataFrame,
    *,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    label_col: str = "primary_label",
) -> pd.DataFrame:
    """Assign `train`, `val`, `test` splits without recording or recordist leakage."""
    split_ratios = ratios or {"train": 0.70, "val": 0.15, "test": 0.15}
    total_ratio = sum(split_ratios.values())
    if not np.isclose(total_ratio, 1.0, atol=1e-4):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    if df.empty:
        out = df.copy()
        out["group_id"] = pd.Series(dtype="object")
        out["split"] = pd.Series(dtype="object")
        return out

    out = df.copy()
    out["group_id"] = compute_leakage_groups(out)

    # Summarize each group by its size and rarest primary class so rare species balance first.
    class_counts = out[label_col].value_counts().to_dict()
    group_records: list[dict[str, object]] = []
    for gid, grp in out.groupby("group_id", sort=False):
        labels = grp[label_col].tolist()
        rarest_label = min(labels, key=lambda lbl: (class_counts.get(lbl, 0), lbl))
        group_records.append(
            {
                "group_id": gid,
                "rarest_label": rarest_label,
                "rarest_freq": class_counts.get(rarest_label, 0),
                "size": len(grp),
                "label_counts": grp[label_col].value_counts().to_dict(),
            }
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(group_records)
    # Sort rarest classes first, larger groups slightly earlier within a class for cleaner packing.
    group_records.sort(key=lambda g: (int(g["rarest_freq"]), -int(g["size"])))

    split_names = ("train", "val", "test")
    split_class_totals: dict[str, dict[str, int]] = {s: {} for s in split_names}
    split_totals: dict[str, int] = {s: 0 for s in split_names}
    group_to_split: dict[str, str] = {}

    for rec in group_records:
        gid = str(rec["group_id"])
        lbl = str(rec["rarest_label"])
        lbl_counts: dict[str, int] = rec["label_counts"]  # type: ignore[assignment]

        # Score each split by how far below its target proportion for `lbl` (and overall) it is.
        current_lbl_total = sum(split_class_totals[s].get(lbl, 0) for s in split_names)
        current_all_total = sum(split_totals.values())

        best_split = "train"
        best_deficit = -float("inf")
        for s in split_names:
            target_r = split_ratios[s]
            actual_lbl_frac = (
                split_class_totals[s].get(lbl, 0) / current_lbl_total
                if current_lbl_total > 0
                else 0.0
            )
            actual_all_frac = (
                split_totals[s] / current_all_total if current_all_total > 0 else 0.0
            )
            # Prioritize balancing the rarest class, then overall split ratio.
            deficit = (target_r - actual_lbl_frac) * 10.0 + (target_r - actual_all_frac)
            if deficit > best_deficit:
                best_deficit = deficit
                best_split = s

        group_to_split[gid] = best_split
        split_totals[best_split] += int(rec["size"])
        for c_lbl, c_cnt in lbl_counts.items():
            split_class_totals[best_split][c_lbl] = (
                split_class_totals[best_split].get(c_lbl, 0) + int(c_cnt)
            )

    out["split"] = out["group_id"].map(group_to_split)
    verify_no_leakage(out)
    return out


def verify_no_leakage(df: pd.DataFrame) -> None:
    """Raise ValueError if any `recording_id` or known `recordist` crosses splits."""
    if df.empty:
        return

    rec_splits = df.groupby("recording_id")["split"].nunique()
    leaked_recs = rec_splits[rec_splits > 1]
    if not leaked_recs.empty:
        raise ValueError(f"Recording leakage detected across splits: {leaked_recs.index.tolist()[:5]}")

    if "recordist" in df.columns:
        normalized = df["recordist"].map(_normalize_recordist)
        valid = df[normalized.notna()].copy()
        if not valid.empty:
            valid["_norm_recordist"] = normalized[normalized.notna()]
            person_splits = valid.groupby("_norm_recordist")["split"].nunique()
            leaked_people = person_splits[person_splits > 1]
            if not leaked_people.empty:
                raise ValueError(
                    f"Recordist leakage detected across splits: {leaked_people.index.tolist()[:5]}"
                )


def _parse_secondary_labels(
    raw_secondary: object,
    primary_code: str,
    catalog: SpeciesCatalog,
) -> list[str]:
    if raw_secondary is None or (isinstance(raw_secondary, float) and np.isnan(raw_secondary)):
        return []
    text = str(raw_secondary).strip()
    if not text or text in {"[]", "nan", "None"}:
        return []

    if text.startswith("[") and text.endswith("]"):
        cleaned = text[1:-1].replace("'", "").replace('"', "")
        tokens = [t.strip() for t in cleaned.split(",") if t.strip()]
    else:
        tokens = [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]

    resolved: list[str] = []
    for tok in tokens:
        code = catalog.resolve_label(tok)
        if code and code != primary_code and code not in resolved:
            resolved.append(code)
    return resolved


def _write_chunk_wav(
    waveform: np.ndarray,
    sr: int,
    start_sec: float,
    window_samples: int,
    dest_path: Path,
) -> Path:
    """Slice, pad/trim to exact `window_samples`, and save as 16-bit PCM WAV."""
    start_idx = max(0, int(round(start_sec * sr)))
    chunk = waveform[start_idx : start_idx + window_samples]
    if chunk.size < window_samples:
        chunk = np.pad(chunk, (0, window_samples - chunk.size))
    pcm = np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(dest_path), sr, pcm)
    return dest_path


def build_manifest_and_splits(
    metadata_csv: Path,
    output_dir: Path,
    cfg: DSPConfig | None = None,
    catalog: SpeciesCatalog | None = None,
    *,
    max_recordings_per_class: int | None = None,
    export_chunks_dir: Path | None = None,
) -> dict[str, object]:
    """Process a raw metadata CSV into active 5s windows and grouped train/val/test CSVs."""
    dsp = cfg or load_dsp_config()
    species_catalog = catalog or load_species_catalog()

    meta_df = pd.read_csv(metadata_csv)
    required_cols = {"recording_id", "primary_label", "audio_path"}
    missing = required_cols - set(meta_df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = output_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    per_class_counts: dict[str, int] = {}
    rows: list[dict[str, object]] = []
    skipped_unknown_label = 0
    skipped_missing_file = 0
    skipped_silent = 0

    for item in meta_df.itertuples(index=False):
        raw_label = str(getattr(item, "primary_label"))
        code = species_catalog.resolve_label(raw_label)
        if code is None:
            skipped_unknown_label += 1
            continue

        if max_recordings_per_class is not None and (
            per_class_counts.get(code, 0) >= max_recordings_per_class
        ):
            continue

        audio_path = Path(str(getattr(item, "audio_path")))
        if not audio_path.is_absolute():
            audio_path = (metadata_csv.parent / audio_path).resolve()
        if not audio_path.exists():
            skipped_missing_file += 1
            continue

        waveform, sr = load_audio(audio_path, target_sr=dsp.sample_rate, mono=dsp.mono)
        windows = select_active_windows(waveform, sr=sr, cfg=dsp)
        if not windows:
            skipped_silent += 1
            continue

        per_class_counts[code] = per_class_counts.get(code, 0) + 1
        rec_id = str(getattr(item, "recording_id")).strip()
        recordist = getattr(item, "recordist", "") if hasattr(item, "recordist") else ""
        source = getattr(item, "source", "unknown") if hasattr(item, "source") else "unknown"
        sec_raw = getattr(item, "secondary_labels", "") if hasattr(item, "secondary_labels") else ""
        secondary = _parse_secondary_labels(sec_raw, code, species_catalog)

        for idx, win in enumerate(windows):
            chunk_id = f"{rec_id}_w{idx}"
            chunk_path_str = ""
            if export_chunks_dir is not None:
                chunk_dest = export_chunks_dir / code / f"{chunk_id}.wav"
                _write_chunk_wav(
                    waveform,
                    sr=sr,
                    start_sec=win.start_sec,
                    window_samples=dsp.window_samples,
                    dest_path=chunk_dest,
                )
                chunk_path_str = str(chunk_dest.resolve())

            rows.append(
                {
                    "chunk_id": chunk_id,
                    "recording_id": rec_id,
                    "recordist": "" if pd.isna(recordist) else str(recordist).strip(),
                    "source": "" if pd.isna(source) else str(source).strip(),
                    "primary_label": code,
                    "label_index": species_catalog.label_to_index(code),
                    "secondary_labels": json.dumps(secondary),
                    "audio_path": str(audio_path),
                    "chunk_path": chunk_path_str,
                    "start_sec": win.start_sec,
                    "end_sec": win.end_sec,
                    "rms_energy": win.rms_energy,
                    "sample_rate": sr,
                }
            )

    manifest_df = pd.DataFrame(rows)
    manifest_path = output_dir / "windows_manifest.csv"
    if manifest_df.empty:
        manifest_df.to_csv(manifest_path, index=False)
        for s in ("train", "val", "test"):
            pd.DataFrame().to_csv(splits_dir / f"{s}.csv", index=False)
        summary = {
            "total_windows": 0,
            "total_recordings": 0,
            "skipped_unknown_label": skipped_unknown_label,
            "skipped_missing_file": skipped_missing_file,
            "skipped_silent": skipped_silent,
            "splits": {},
        }
        (splits_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    split_df = assign_grouped_splits(
        manifest_df,
        ratios=dsp.split_ratios,
        seed=dsp.random_seed,
        label_col="primary_label",
    )
    split_df.to_csv(manifest_path, index=False)

    split_stats: dict[str, dict[str, object]] = {}
    for s in ("train", "val", "test"):
        sub = split_df[split_df["split"] == s].reset_index(drop=True)
        sub.to_csv(splits_dir / f"{s}.csv", index=False)
        split_stats[s] = {
            "windows": int(len(sub)),
            "recordings": int(sub["recording_id"].nunique()) if not sub.empty else 0,
            "class_counts": sub["primary_label"].value_counts().to_dict() if not sub.empty else {},
        }

    summary = {
        "total_windows": int(len(split_df)),
        "total_recordings": int(split_df["recording_id"].nunique()),
        "skipped_unknown_label": skipped_unknown_label,
        "skipped_missing_file": skipped_missing_file,
        "skipped_silent": skipped_silent,
        "splits": split_stats,
    }
    (splits_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build active-window manifest and grouped splits.")
    parser.add_argument("--metadata", type=Path, required=True, help="Path to unified raw metadata CSV.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for manifest and splits.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap on recordings per class.")
    parser.add_argument(
        "--export-chunks-dir",
        type=Path,
        default=None,
        help="Optional directory to materialize fixed 5-second 32 kHz mono WAV chunks.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = build_manifest_and_splits(
        metadata_csv=args.metadata,
        output_dir=args.output_dir,
        max_recordings_per_class=args.max_per_class,
        export_chunks_dir=args.export_chunks_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
