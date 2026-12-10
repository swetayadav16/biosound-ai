"""Day 12 hardening tests: silent audio, heavy ambient noise, overlapping calls, and failure handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from scipy.io import wavfile

from backend.app.core.config import Settings
from backend.app.main import create_app
from ml.src.config import REPO_ROOT, load_species_catalog
from ml.src.inference import run_inference


def _write_wav_bytes(path: Path, sr: int, samples: np.ndarray) -> bytes:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)
    return path.read_bytes()


class HardeningEdgeCaseTests(unittest.TestCase):
    def test_silent_audio_completes_with_zero_detections(self) -> None:
        catalog = load_species_catalog()

        def quiet_predictor(mels: np.ndarray) -> np.ndarray:
            probs = np.full((mels.shape[0], catalog.num_classes), 0.02, dtype=np.float32)
            probs[:, catalog.label_to_index("background_noise")] = 0.90
            return probs

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_path = tmp_dir / "silent.wav"
            spec_path = tmp_dir / "silent_spec.png"
            _write_wav_bytes(wav_path, 32000, np.zeros(32000 * 6, dtype=np.float32))

            res = run_inference(wav_path, predictor=quiet_predictor, spectrogram_path=spec_path)
            self.assertEqual(res["detections"], [])
            self.assertEqual(res["species_summary"], [])
            self.assertGreaterEqual(res["ambient_noise_score"], 0.89)
            self.assertTrue(spec_path.exists())

    def test_traffic_noise_suppresses_borderline_false_positives(self) -> None:
        catalog = load_species_catalog()

        def noisy_predictor(mels: np.ndarray) -> np.ndarray:
            probs = np.full((mels.shape[0], catalog.num_classes), 0.05, dtype=np.float32)
            probs[:, catalog.label_to_index("houcro1")] = 0.44  # Just above 0.40 threshold
            probs[:, catalog.label_to_index("background_noise")] = 0.92
            return probs

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_path = tmp_dir / "traffic.wav"
            noise = np.random.default_rng(11).normal(0, 0.2, size=32000 * 6).astype(np.float32)
            _write_wav_bytes(wav_path, 32000, noise)

            res = run_inference(wav_path, predictor=noisy_predictor)
            self.assertEqual(res["detections"], [])
            self.assertAlmostEqual(res["ambient_noise_score"], 0.92, places=3)

    def test_overlapping_bird_calls_preserve_both_species(self) -> None:
        catalog = load_species_catalog()

        def overlap_predictor(mels: np.ndarray) -> np.ndarray:
            probs = np.full((mels.shape[0], catalog.num_classes), 0.03, dtype=np.float32)
            probs[:, catalog.label_to_index("asikoe2")] = 0.89
            probs[:, catalog.label_to_index("copbar1")] = 0.82
            probs[:, catalog.label_to_index("background_noise")] = 0.18
            return probs

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "overlap.wav"
            t = np.linspace(0, 8.0, 32000 * 8, endpoint=False)
            sig = (0.25 * np.sin(2 * np.pi * 1100.0 * t) + 0.25 * np.sin(2 * np.pi * 2400.0 * t)).astype(
                np.float32
            )
            _write_wav_bytes(wav_path, 32000, sig)

            res = run_inference(wav_path, predictor=overlap_predictor)
            codes = {d["ebird_code"] for d in res["detections"]}
            self.assertEqual(codes, {"asikoe2", "copbar1"})
            self.assertEqual(res["detections"][0]["start_sec"], 0.0)
            self.assertEqual(res["detections"][0]["end_sec"], 8.0)

    def test_corrupted_wav_marks_recording_failed_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            settings = Settings(
                app_env="test",
                database_url=f"sqlite:///{(tmp_dir / 'err.db').as_posix()}",
                storage_dir=tmp_dir / "storage",
                audio_dir=tmp_dir / "storage" / "audio",
                spectrogram_dir=tmp_dir / "storage" / "spectrograms",
                onnx_model_path=REPO_ROOT / "ml" / "checkpoints" / "missing.onnx",
                experiments_dir=tmp_dir / "experiments",
                cors_origins=("http://localhost:5173",),
                max_upload_bytes=5 * 1024 * 1024,
                allow_demo_predictor=True,
            )
            app = create_app(settings=settings)
            with TestClient(app) as client:
                up = client.post(
                    "/api/v1/recordings/upload",
                    files={"file": ("corrupt.wav", b"not_a_real_riff_wav", "audio/wav")},
                )
                self.assertEqual(up.status_code, 201)
                rec_id = up.json()["recording_id"]

                trig = client.post(f"/api/v1/analysis/{rec_id}")
                self.assertEqual(trig.status_code, 202)

                res = client.get(f"/api/v1/analysis/{rec_id}/results")
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["status"], "failed")
                self.assertTrue(res.json()["error_message"])
            app.state.engine.dispose()


if __name__ == "__main__":
    unittest.main()
