"""Unit & smoke tests for Days 3-5 Mel spectrograms, Dataset, BaselineCNN, metrics, and training."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.io import wavfile

from ml.src.config import load_dsp_config, load_species_catalog
from ml.src.dataset import apply_spec_augment, encode_multilabel_target, mixup_batch
from ml.src.evaluate import compute_multilabel_metrics
from ml.src.export_onnx import export_checkpoint_to_onnx
from ml.src.mel import (
    compute_log_mel_spectrogram,
    render_mel_spectrogram_png,
    target_mel_frames,
)
from ml.src.models import build_model
from ml.src.train import train_model


def _write_wav(path: Path, sr: int = 32000, seconds: float = 5.0, freq: float = 1500.0) -> None:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    audio = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


class MelAndAugmentationTests(unittest.TestCase):
    def test_log_mel_shape_and_range(self) -> None:
        cfg = load_dsp_config()
        sr = cfg.sample_rate
        t = np.linspace(0, 5.0, int(5.0 * sr), endpoint=False)
        audio = (0.25 * np.sin(2 * np.pi * 2200.0 * t)).astype(np.float32)

        mel = compute_log_mel_spectrogram(audio, cfg, fixed_frames=target_mel_frames(cfg))
        self.assertEqual(mel.shape, (cfg.n_mels, target_mel_frames(cfg)))
        self.assertEqual(mel.dtype, np.float32)
        self.assertGreaterEqual(float(mel.min()), 0.0)
        self.assertLessEqual(float(mel.max()), 1.0)

    def test_render_mel_spectrogram_png_creates_valid_rgb_image(self) -> None:
        cfg = load_dsp_config()
        audio = np.random.default_rng(7).normal(0, 0.05, size=cfg.sample_rate * 6).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "spec.png"
            w, h = render_mel_spectrogram_png(audio, cfg, png_path, height_px=256)
            self.assertTrue(png_path.exists())
            self.assertEqual(h, 256)
            self.assertGreaterEqual(w, 320)
            with Image.open(png_path) as img:
                self.assertEqual(img.mode, "RGB")
                self.assertEqual(img.size, (w, h))

    def test_multilabel_encoding_specaugment_and_mixup(self) -> None:
        catalog = load_species_catalog()
        target = encode_multilabel_target("asikoe2", "['commyn', 'unknown_sp']", catalog)
        self.assertEqual(target.shape, (catalog.num_classes,))
        self.assertEqual(target[catalog.label_to_index("asikoe2")], 1.0)
        self.assertEqual(target[catalog.label_to_index("commyn")], 1.0)
        self.assertEqual(float(target.sum()), 2.0)

        spec = torch.ones((1, 128, 500), dtype=torch.float32)
        aug = apply_spec_augment(spec, rng=np.random.default_rng(1))
        self.assertEqual(aug.shape, spec.shape)

        x = torch.randn(4, 1, 128, 500)
        y = torch.zeros(4, 16)
        y[:, 0] = 1.0
        mx, my = mixup_batch(x, y, alpha=0.4)
        self.assertEqual(mx.shape, x.shape)
        self.assertEqual(my.shape, y.shape)


class ModelMetricsAndTrainingSmokeTests(unittest.TestCase):
    def test_baseline_cnn_forward_logits_shape(self) -> None:
        cfg = load_dsp_config()
        model = build_model("cnn_baseline", num_classes=16, pretrained=False)
        x = torch.randn(2, 1, cfg.n_mels, target_mel_frames(cfg))
        out = model(x)
        self.assertEqual(out.shape, (2, 16))

    def test_compute_multilabel_metrics_outputs_expected_keys(self) -> None:
        catalog = load_species_catalog()
        y_true = np.zeros((4, catalog.num_classes), dtype=np.float32)
        y_true[0, 0] = 1.0
        y_true[1, 1] = 1.0
        y_true[2, 0] = 1.0
        y_true[3, 15] = 1.0

        y_prob = np.full_like(y_true, 0.05)
        y_prob[0, 0] = 0.9
        y_prob[1, 1] = 0.85
        y_prob[2, 0] = 0.8
        y_prob[3, 15] = 0.95

        metrics = compute_multilabel_metrics(y_true, y_prob, catalog, threshold=0.4)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertAlmostEqual(metrics["micro_f1"], 1.0)
        self.assertEqual(len(metrics["per_class"]), 16)
        self.assertEqual(len(metrics["confusion_matrix"]["matrix"]), 16)

    def test_train_model_cnn_baseline_1_epoch_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            splits_dir.mkdir()
            ckpt_dir = root / "checkpoints"
            exp_dir = root / "experiments"

            for split_name, count in (("train", 4), ("val", 2), ("test", 2)):
                rows = []
                for i in range(count):
                    wav = root / f"{split_name}_{i}.wav"
                    label = "compea" if i % 2 == 0 else "background_noise"
                    _write_wav(wav, freq=1800.0 if label == "compea" else 400.0)
                    rows.append(
                        {
                            "chunk_id": f"{split_name}_{i}",
                            "recording_id": f"rec_{split_name}_{i}",
                            "primary_label": label,
                            "secondary_labels": "[]",
                            "audio_path": str(wav),
                            "chunk_path": str(wav),
                            "start_sec": 0.0,
                            "end_sec": 5.0,
                        }
                    )
                pd.DataFrame(rows).to_csv(splits_dir / f"{split_name}.csv", index=False)

            summary = train_model(
                splits_dir=splits_dir,
                arch="cnn_baseline",
                run_name="cnn_smoke",
                epochs=1,
                batch_size=2,
                mixup_alpha=0.0,
                pretrained=False,
                num_workers=0,
                checkpoint_dir=ckpt_dir,
                experiments_dir=exp_dir,
            )

            ckpt_path = Path(summary["checkpoint_path"])
            report_path = Path(summary["report_path"])
            self.assertTrue(ckpt_path.exists())
            self.assertTrue(report_path.exists())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["loss"], "BCEWithLogitsLoss")
            self.assertEqual(len(report["history"]), 1)

            if importlib.util.find_spec("onnx") is not None:
                onnx_path = ckpt_dir / "smoke.onnx"
                meta = export_checkpoint_to_onnx(
                    ckpt_path,
                    onnx_path,
                    verify_parity=importlib.util.find_spec("onnxruntime") is not None,
                )
                self.assertTrue(onnx_path.exists())
                self.assertEqual(meta["output_activation"], "sigmoid")


if __name__ == "__main__":
    unittest.main()
