"""Backend FastAPI integration tests and no-PyTorch hygiene checks."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from ml.src.config import REPO_ROOT, load_species_catalog


class BackendHygieneTests(unittest.TestCase):
    def test_backend_never_imports_torch(self) -> None:
        backend_dir = REPO_ROOT / "backend"
        for py_file in backend_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, {"torch", "torchaudio"}, f"{py_file} imports {top}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, {"torch", "torchaudio"}, f"{py_file} imports {top}")


class BackendAPIIntegrationTests(unittest.TestCase):
    def test_full_upload_analyze_feedback_and_metrics_flow(self) -> None:
        catalog = load_species_catalog()
        fixture = REPO_ROOT / "tests" / "fixtures" / "sample_bird.wav"
        self.assertTrue(fixture.exists())

        def fake_predictor(mels: np.ndarray) -> np.ndarray:
            probs = np.full((mels.shape[0], catalog.num_classes), 0.04, dtype=np.float32)
            probs[0, catalog.label_to_index("asikoe2")] = 0.93
            if mels.shape[0] > 1:
                probs[1, catalog.label_to_index("asikoe2")] = 0.87
                probs[1, catalog.label_to_index("commyn")] = 0.76
            probs[:, catalog.label_to_index("background_noise")] = 0.12
            return probs

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            exp_dir = tmp_dir / "experiments"
            exp_dir.mkdir()
            (exp_dir / "cnn_baseline.json").write_text(
                json.dumps({"run_name": "cnn_baseline", "test_metrics": {"macro_f1": 0.71, "mAP": 0.75}}),
                encoding="utf-8",
            )
            (exp_dir / "efficientnet_b0.json").write_text(
                json.dumps({"run_name": "efficientnet_b0", "test_metrics": {"macro_f1": 0.86, "mAP": 0.90}}),
                encoding="utf-8",
            )
            (exp_dir / "model_comparison.json").write_text(
                json.dumps({"winner": "efficientnet_b0"}),
                encoding="utf-8",
            )

            settings = Settings(
                app_env="test",
                database_url=f"sqlite:///{(tmp_dir / 'test.db').as_posix()}",
                storage_dir=tmp_dir / "storage",
                audio_dir=tmp_dir / "storage" / "audio",
                spectrogram_dir=tmp_dir / "storage" / "spectrograms",
                onnx_model_path=tmp_dir / "missing.onnx",
                experiments_dir=exp_dir,
                cors_origins=("http://localhost:5173",),
                max_upload_bytes=10 * 1024 * 1024,
                allow_demo_predictor=False,
            )

            app = create_app(settings=settings, custom_predictor=fake_predictor)
            with TestClient(app) as client:
                # 1. Health & Species
                health = client.get("/api/v1/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["active_model_version"], "v2.0")

                species = client.get("/api/v1/species")
                self.assertEqual(species.status_code, 200)
                self.assertEqual(species.json()["num_classes"], 16)

                # 2. Reject unsupported file format
                bad_upload = client.post(
                    "/api/v1/recordings/upload",
                    files={"file": ("notes.txt", b"not audio", "text/plain")},
                )
                self.assertEqual(bad_upload.status_code, 400)

                # 3. Upload real WAV fixture
                up = client.post(
                    "/api/v1/recordings/upload",
                    files={"file": ("sample_bird.wav", fixture.read_bytes(), "audio/wav")},
                )
                self.assertEqual(up.status_code, 201)
                rec_id = up.json()["recording_id"]

                # 4. Trigger background analysis
                trig = client.post(f"/api/v1/analysis/{rec_id}", json={"threshold": 0.4})
                self.assertEqual(trig.status_code, 202)

                # 5. Fetch analysis results
                res = client.get(f"/api/v1/analysis/{rec_id}/results")
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["status"], "completed")
                self.assertEqual(body["native_sample_rate"], 16000)
                self.assertEqual(body["processed_sample_rate"], 32000)
                self.assertEqual(len(body["detections"]), 2)
                self.assertEqual(body["species_summary"][0]["ebird_code"], "asikoe2")

                # 6. Fetch spectrogram PNG and audio stream
                spec_resp = client.get(body["spectrogram_url"])
                self.assertEqual(spec_resp.status_code, 200)
                self.assertEqual(spec_resp.headers["content-type"], "image/png")

                audio_resp = client.get(body["audio_url"])
                self.assertEqual(audio_resp.status_code, 200)

                # 7. Submit HITL feedback (verify + correct + validation check)
                det_id = body["detections"][0]["id"]
                fb1 = client.post(
                    "/api/v1/feedback",
                    json={"recording_id": rec_id, "detection_id": det_id, "action": "verified"},
                )
                self.assertEqual(fb1.status_code, 201)

                fb_bad = client.post(
                    "/api/v1/feedback",
                    json={"recording_id": rec_id, "detection_id": det_id, "action": "corrected"},
                )
                self.assertEqual(fb_bad.status_code, 400)

                fb2 = client.post(
                    "/api/v1/feedback",
                    json={
                        "recording_id": rec_id,
                        "detection_id": body["detections"][1]["id"],
                        "action": "corrected",
                        "corrected_ebird_code": "copbar1",
                        "notes": "Barbet call overlapping",
                    },
                )
                self.assertEqual(fb2.status_code, 201)
                self.assertEqual(fb2.json()["annotation"]["corrected_common_name"], "Coppersmith Barbet")

                # 8. Recordings list & model metrics
                recs = client.get("/api/v1/recordings")
                self.assertEqual(recs.status_code, 200)
                self.assertEqual(recs.json()[0]["detection_count"], 2)

                metrics = client.get("/api/v1/models/metrics")
                self.assertEqual(metrics.status_code, 200)
                m_body = metrics.json()
                self.assertEqual(m_body["comparison"]["winner"], "efficientnet_b0")
                self.assertEqual(m_body["annotation_stats"], {"verified": 1, "corrected": 1, "rejected": 0})
                self.assertIn("cnn_baseline", m_body["experiments"])

            app.state.engine.dispose()


if __name__ == "__main__":
    unittest.main()
