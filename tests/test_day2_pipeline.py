"""Unit and integration tests for Day 2 dataset acquisition, cleaning, chunk export, and QA."""

from __future__ import annotations

import os
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

from ml.src.config import load_dsp_config
from ml.src.download_data import (
    _safe_extract_zip,
    clean_raw_metadata,
    prepare_birdclef_subset,
    prepare_esc50_background,
)
from ml.src.env_loader import load_env_file
from ml.src.prepare_day2 import run_day2_pipeline
from ml.src.validate_dataset import validate_splits


def _write_tone_wav(path: Path, sr: int = 32000, seconds: float = 6.0, amp: float = 0.3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    samples = (amp * np.sin(2 * np.pi * 1600.0 * t)).astype(np.float32)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


class EnvAndSecurityTests(unittest.TestCase):
    def test_load_env_file_respects_existing_env_and_strips_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# comment\n"
                'BIOSOUND_TEST_A="hello_world"\n'
                "BIOSOUND_TEST_B='single_quoted'\n"
                "export BIOSOUND_TEST_C=already_set_override\n",
                encoding="utf-8",
            )
            os.environ["BIOSOUND_TEST_C"] = "original_value"
            try:
                loaded = load_env_file(env_file)
                self.assertEqual(loaded, 2)
                self.assertEqual(os.environ.get("BIOSOUND_TEST_A"), "hello_world")
                self.assertEqual(os.environ.get("BIOSOUND_TEST_B"), "single_quoted")
                self.assertEqual(os.environ.get("BIOSOUND_TEST_C"), "original_value")
            finally:
                for k in ("BIOSOUND_TEST_A", "BIOSOUND_TEST_B", "BIOSOUND_TEST_C"):
                    os.environ.pop(k, None)

    def test_safe_extract_zip_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bad_zip = tmp_dir / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.txt", "malicious")
            with self.assertRaises(ValueError):
                _safe_extract_zip(bad_zip, tmp_dir / "extract")


class DatasetPreparationAndQATests(unittest.TestCase):
    def test_clean_raw_metadata_drops_duplicates_and_empty_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            valid_wav = tmp_dir / "valid.wav"
            empty_wav = tmp_dir / "empty.wav"
            _write_tone_wav(valid_wav)
            empty_wav.write_bytes(b"")

            df = pd.DataFrame(
                [
                    {"recording_id": "r1", "primary_label": "compea", "audio_path": str(valid_wav)},
                    {"recording_id": "r1", "primary_label": "compea", "audio_path": str(valid_wav)},
                    {"recording_id": "r2", "primary_label": "compea", "audio_path": str(empty_wav)},
                    {"recording_id": "r3", "primary_label": "compea", "audio_path": str(tmp_dir / "missing.wav")},
                ]
            )
            cleaned = clean_raw_metadata(df)
            self.assertEqual(len(cleaned), 1)
            self.assertEqual(cleaned.iloc[0]["recording_id"], "r1")

    def test_day2_pipeline_with_birdclef_esc50_and_chunk_export(self) -> None:
        cfg = load_dsp_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc_dir = root / "birdclef"
            esc_dir = root / "esc50"
            out_dir = root / "processed"

            # Mock BirdCLEF 2024 layout (6 target recordings + 1 non-target species that must be filtered out)
            bc_rows = []
            for i in range(6):
                rel = f"asikoe2/bc_{i}.wav"
                _write_tone_wav(bc_dir / "train_audio" / rel)
                bc_rows.append(
                    {
                        "primary_label": "asikoe2",
                        "secondary_labels": "['commyn']" if i == 0 else "[]",
                        "author": f"Author_{i}",
                        "rating": 5.0 - i * 0.2,
                        "filename": rel,
                    }
                )
            _write_tone_wav(bc_dir / "train_audio" / "otherbird/skip.wav")
            bc_rows.append(
                {
                    "primary_label": "otherbird",
                    "secondary_labels": "[]",
                    "author": "SkipAuthor",
                    "rating": 5.0,
                    "filename": "otherbird/skip.wav",
                }
            )
            (bc_dir / "train_metadata.csv").parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(bc_rows).to_csv(bc_dir / "train_metadata.csv", index=False)

            # Mock ESC-50 layout (6 ambient clips + 1 unrelated category)
            esc_rows = []
            for i in range(6):
                fname = f"1-{i}-A-10.wav"
                _write_tone_wav(esc_dir / "audio" / fname, seconds=5.0)
                esc_rows.append({"filename": fname, "category": "rain", "src_file": f"src_{i}"})
            _write_tone_wav(esc_dir / "audio" / "skip.wav", seconds=5.0)
            esc_rows.append({"filename": "skip.wav", "category": "rooster", "src_file": "src_skip"})
            (esc_dir / "meta").mkdir(parents=True, exist_ok=True)
            pd.DataFrame(esc_rows).to_csv(esc_dir / "meta" / "esc50.csv", index=False)

            bc_df = prepare_birdclef_subset(bc_dir)
            esc_df = prepare_esc50_background(esc_dir)
            self.assertEqual(len(bc_df), 6)
            self.assertEqual(len(esc_df), 6)

            result = run_day2_pipeline(
                output_dir=out_dir,
                birdclef_dir=bc_dir,
                esc50_dir=esc_dir,
                export_chunks=True,
                cfg=cfg,
            )

            self.assertEqual(result["raw_recordings"], 12)
            self.assertTrue(result["qa_report"]["passed"])
            self.assertTrue((out_dir / "splits" / "qa_report.json").exists())

            # Verify exported 5-second WAV chunk length matches 32 kHz * 5s = 160,000 samples.
            train_df = pd.read_csv(out_dir / "splits" / "train.csv")
            chunk_path = Path(str(train_df.iloc[0]["chunk_path"]))
            self.assertTrue(chunk_path.exists())
            sr_chunk, pcm = wavfile.read(str(chunk_path))
            self.assertEqual(sr_chunk, cfg.sample_rate)
            self.assertEqual(len(pcm), cfg.window_samples)

    def test_validate_splits_catches_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            splits_dir = Path(tmp)
            wav = splits_dir / "a.wav"
            _write_tone_wav(wav)

            common_row = {
                "chunk_id": "c1",
                "recording_id": "rec_leaked",
                "recordist": "alice",
                "primary_label": "compea",
                "audio_path": str(wav),
                "rms_energy": 0.1,
            }
            pd.DataFrame([common_row]).to_csv(splits_dir / "train.csv", index=False)
            pd.DataFrame([{**common_row, "chunk_id": "c2"}]).to_csv(splits_dir / "val.csv", index=False)
            pd.DataFrame([{**common_row, "chunk_id": "c3", "recording_id": "rec_ok", "recordist": "bob"}]).to_csv(
                splits_dir / "test.csv", index=False
            )

            report = validate_splits(splits_dir, verify_files=True)
            self.assertFalse(report["passed"])
            self.assertTrue(any("leakage" in err.lower() for err in report["errors"]))


if __name__ == "__main__":
    unittest.main()
