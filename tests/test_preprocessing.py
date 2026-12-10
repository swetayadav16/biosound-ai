"""Unit tests for Day 1 BioSound AI preprocessing, RMS peak slicing, and grouped splits."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

from ml.src.audio_io import load_audio
from ml.src.config import load_dsp_config, load_species_catalog
from ml.src.preprocessing import (
    assign_grouped_splits,
    build_manifest_and_splits,
    select_active_windows,
    verify_no_leakage,
)


def _write_test_wav(path: Path, sr: int, samples: np.ndarray) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


class ConfigTests(unittest.TestCase):
    def test_catalog_has_15_birds_plus_background(self) -> None:
        catalog = load_species_catalog()
        self.assertEqual(catalog.num_classes, 16)
        self.assertEqual(len(catalog.bird_classes), 15)
        self.assertEqual(catalog.resolve_label("Pavo cristatus"), "compea")
        self.assertEqual(catalog.resolve_label("asikoe2"), "asikoe2")
        self.assertEqual(catalog.label_to_index("background_noise"), 15)

    def test_dsp_config_values(self) -> None:
        cfg = load_dsp_config()
        self.assertEqual(cfg.sample_rate, 32000)
        self.assertEqual(cfg.window_seconds, 5.0)
        self.assertAlmostEqual(sum(cfg.split_ratios.values()), 1.0)


class AudioAndWindowingTests(unittest.TestCase):
    def test_load_audio_resamples_stereo_to_32k_mono(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "stereo_44k.wav"
            sr_in = 44100
            t = np.linspace(0, 1.0, sr_in, endpoint=False)
            left = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
            right = 0.3 * np.sin(2 * np.pi * 1000.0 * t)
            stereo = np.stack([left, right], axis=1)
            _write_test_wav(wav_path, sr_in, stereo)

            mono, sr_out = load_audio(wav_path, target_sr=32000, mono=True)
            self.assertEqual(sr_out, 32000)
            self.assertEqual(mono.ndim, 1)
            self.assertAlmostEqual(len(mono), 32000, delta=10)

    def test_select_active_windows_skips_silence_and_finds_peak(self) -> None:
        cfg = load_dsp_config()
        sr = cfg.sample_rate
        # 20s clip: silence everywhere except a strong bird-like tone from 10s to 15s.
        audio = np.zeros(int(20 * sr), dtype=np.float32)
        t = np.linspace(0, 5.0, int(5 * sr), endpoint=False)
        audio[int(10 * sr) : int(15 * sr)] = 0.4 * np.sin(2 * np.pi * 2400.0 * t)

        windows = select_active_windows(audio, sr=sr, cfg=cfg)
        self.assertGreaterEqual(len(windows), 1)
        # Highest-energy 5s window should overlap the 10s-15s burst.
        best = max(windows, key=lambda w: w.rms_energy)
        self.assertGreaterEqual(best.start_sec, 7.5)
        self.assertLessEqual(best.end_sec, 17.5)

    def test_completely_silent_audio_returns_no_windows(self) -> None:
        cfg = load_dsp_config()
        silent = np.zeros(int(10 * cfg.sample_rate), dtype=np.float32)
        self.assertEqual(select_active_windows(silent, sr=cfg.sample_rate, cfg=cfg), [])


class GroupedSplitTests(unittest.TestCase):
    def test_no_recording_or_recordist_leakage(self) -> None:
        rows = []
        # 10 recordings across 2 species; some share recordists and multiple windows per recording.
        for rec_idx in range(12):
            species = "asikoe2" if rec_idx < 6 else "commyn"
            recordist = f"recordist_{rec_idx // 2}"
            for win_idx in range(3):
                rows.append(
                    {
                        "chunk_id": f"r{rec_idx}_w{win_idx}",
                        "recording_id": f"rec_{rec_idx}",
                        "recordist": recordist,
                        "primary_label": species,
                    }
                )
        df = pd.DataFrame(rows)
        split_df = assign_grouped_splits(df, ratios={"train": 0.7, "val": 0.15, "test": 0.15}, seed=42)

        verify_no_leakage(split_df)
        self.assertEqual(set(split_df["split"].unique()), {"train", "val", "test"})

    def test_unknown_recordists_do_not_collapse_into_one_group(self) -> None:
        rows = [
            {"recording_id": f"rec_{i}", "recordist": "unknown", "primary_label": "compea"}
            for i in range(6)
        ]
        split_df = assign_grouped_splits(pd.DataFrame(rows), seed=42)
        verify_no_leakage(split_df)
        self.assertEqual(set(split_df["split"].unique()), {"train", "val", "test"})

    def test_end_to_end_manifest_and_splits_from_wav_files(self) -> None:
        cfg = load_dsp_config()
        sr = cfg.sample_rate
        t = np.linspace(0, 6.0, int(6 * sr), endpoint=False)
        tone = (0.3 * np.sin(2 * np.pi * 1800.0 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            audio_dir = tmp_dir / "audio"
            audio_dir.mkdir()

            meta_rows = []
            for i in range(6):
                wav_path = audio_dir / f"bird_{i}.wav"
                _write_test_wav(wav_path, sr, tone)
                meta_rows.append(
                    {
                        "recording_id": f"rec_{i}",
                        "primary_label": "compea" if i < 3 else "background_noise",
                        "recordist": f"user_{i}",
                        "source": "synthetic_test",
                        "audio_path": str(wav_path),
                    }
                )

            meta_csv = tmp_dir / "metadata.csv"
            pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

            out_dir = tmp_dir / "processed"
            summary = build_manifest_and_splits(meta_csv, out_dir, cfg=cfg)

            self.assertEqual(summary["total_recordings"], 6)
            self.assertGreaterEqual(summary["total_windows"], 6)
            self.assertTrue((out_dir / "windows_manifest.csv").exists())
            self.assertTrue((out_dir / "splits" / "train.csv").exists())
            self.assertTrue((out_dir / "splits" / "val.csv").exists())
            self.assertTrue((out_dir / "splits" / "test.csv").exists())
            summary_json = json.loads((out_dir / "splits" / "split_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json["total_recordings"], 6)


if __name__ == "__main__":
    unittest.main()
