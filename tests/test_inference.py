"""Unit and end-to-end fixture tests for Day 6 standalone ONNX inference engine."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ml.src.config import REPO_ROOT, load_dsp_config, load_species_catalog
from ml.src.inference import (
    SlidingWindow,
    merge_window_detections,
    run_inference,
    slice_sliding_windows,
)


class InferenceModuleHygieneTests(unittest.TestCase):
    def test_inference_module_never_imports_torch(self) -> None:
        src = (REPO_ROOT / "ml" / "src" / "inference.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("torch", imported)
        self.assertNotIn("torchaudio", imported)


class SlidingWindowAndMergingTests(unittest.TestCase):
    def test_sliding_windows_on_8s_audio_and_short_audio(self) -> None:
        cfg = load_dsp_config()
        sr = cfg.sample_rate
        eight_sec = np.zeros(int(8.0 * sr), dtype=np.float32)
        windows = slice_sliding_windows(eight_sec, sr=sr, cfg=cfg)
        self.assertEqual([(w.start_sec, w.end_sec) for w in windows], [(0.0, 5.0), (2.5, 7.5), (3.0, 8.0)])

        two_sec = np.zeros(int(2.0 * sr), dtype=np.float32)
        short_windows = slice_sliding_windows(two_sec, sr=sr, cfg=cfg)
        self.assertEqual(len(short_windows), 1)
        self.assertEqual(short_windows[0].waveform.size, cfg.window_samples)

    def test_merge_consecutive_windows_and_noise_gating(self) -> None:
        catalog = load_species_catalog()
        windows = [
            SlidingWindow(0, 0.0, 5.0, np.zeros(10, dtype=np.float32)),
            SlidingWindow(1, 2.5, 7.5, np.zeros(10, dtype=np.float32)),
            SlidingWindow(2, 10.0, 15.0, np.zeros(10, dtype=np.float32)),
        ]
        probs = np.zeros((3, catalog.num_classes), dtype=np.float32)

        koel_idx = catalog.label_to_index("asikoe2")
        myna_idx = catalog.label_to_index("commyn")
        bg_idx = catalog.label_to_index("background_noise")

        # Windows 0 & 1 should merge for Asian Koel into [0.0, 7.5].
        probs[0, koel_idx] = 0.72
        probs[1, koel_idx] = 0.88
        # Window 2 has borderline Common Myna suppressed by strong background_noise.
        probs[2, myna_idx] = 0.42
        probs[2, bg_idx] = 0.90

        detections = merge_window_detections(windows, probs, catalog, threshold=0.4)
        self.assertEqual(len(detections), 1)
        det = detections[0]
        self.assertEqual(det["ebird_code"], "asikoe2")
        self.assertEqual(det["start_sec"], 0.0)
        self.assertEqual(det["end_sec"], 7.5)
        self.assertAlmostEqual(det["confidence"], 0.88, places=4)
        self.assertAlmostEqual(det["mean_confidence"], 0.8, places=4)
        self.assertEqual(det["window_count"], 2)

    def test_end_to_end_inference_on_sample_bird_fixture(self) -> None:
        fixture = REPO_ROOT / "tests" / "fixtures" / "sample_bird.wav"
        self.assertTrue(fixture.exists())
        self.assertLess(fixture.stat().st_size, 300 * 1024)

        catalog = load_species_catalog()
        observed_shapes: list[tuple[int, ...]] = []

        def fake_predictor(mels: np.ndarray) -> np.ndarray:
            observed_shapes.append(mels.shape)
            probs = np.full((mels.shape[0], catalog.num_classes), 0.05, dtype=np.float32)
            probs[0, catalog.label_to_index("asikoe2")] = 0.91
            if mels.shape[0] > 1:
                probs[1, catalog.label_to_index("asikoe2")] = 0.84
                probs[1, catalog.label_to_index("copbar1")] = 0.78
            probs[:, catalog.label_to_index("background_noise")] = 0.15
            return probs

        with tempfile.TemporaryDirectory() as tmp:
            spec_out = Path(tmp) / "sample_spec.png"
            result = run_inference(
                fixture,
                predictor=fake_predictor,
                spectrogram_path=spec_out,
            )

            self.assertEqual(observed_shapes[0], (3, 1, 128, 500))
            self.assertEqual(result["audio_metadata"]["native_sample_rate"], 16000)
            self.assertEqual(result["audio_metadata"]["processed_sample_rate"], 32000)
            self.assertEqual(result["window_count"], 3)
            self.assertEqual(len(result["detections"]), 2)
            self.assertEqual(result["species_summary"][0]["ebird_code"], "asikoe2")
            self.assertTrue(spec_out.exists())
            with Image.open(spec_out) as img:
                self.assertEqual(img.mode, "RGB")
            # Ensure output is strictly JSON-serializable.
            json.dumps(result)


if __name__ == "__main__":
    unittest.main()
