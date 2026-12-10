"""Export a trained BioSound AI PyTorch checkpoint to ONNX and verify numerical parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from ml.src.config import REPO_ROOT, load_dsp_config, load_species_catalog
from ml.src.mel import target_mel_frames
from ml.src.models import build_model


class ProbabilityWrapper(nn.Module):
    """Wraps raw multi-label logits with Sigmoid so ONNX directly outputs probabilities."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.backbone(x))


def export_checkpoint_to_onnx(
    checkpoint_path: Path,
    output_onnx_path: Path,
    *,
    opset_version: int = 17,
    verify_parity: bool = True,
) -> dict[str, object]:
    """Export `.pt` model checkpoint to ONNX and verify output parity with onnxruntime."""
    cfg = load_dsp_config()
    catalog = load_species_catalog()

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    arch = str(ckpt["arch"])
    num_classes = int(ckpt.get("num_classes", catalog.num_classes))

    backbone = build_model(arch, num_classes=num_classes, pretrained=False)
    backbone.load_state_dict(ckpt["model_state_dict"])
    backbone.eval()

    wrapped = ProbabilityWrapper(backbone).eval()
    n_frames = target_mel_frames(cfg)
    dummy_input = torch.randn(1, 1, cfg.n_mels, n_frames, dtype=torch.float32)

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        dummy_input,
        str(output_onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["mel_spectrogram"],
        output_names=["probabilities"],
        dynamic_axes={
            "mel_spectrogram": {0: "batch_size"},
            "probabilities": {0: "batch_size"},
        },
    )

    with torch.no_grad():
        torch_out = wrapped(dummy_input).numpy()

    max_abs_diff: float | None = None
    if verify_parity:
        import onnxruntime as ort  # type: ignore

        session = ort.InferenceSession(str(output_onnx_path), providers=["CPUExecutionProvider"])
        ort_out = session.run(["probabilities"], {"mel_spectrogram": dummy_input.numpy()})[0]
        max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
        if max_abs_diff > 1e-4:
            raise RuntimeError(f"ONNX parity check failed: max_abs_diff={max_abs_diff:.6f}")

    meta = {
        "arch": arch,
        "run_name": ckpt.get("run_name", arch),
        "num_classes": num_classes,
        "input_shape": ["batch_size", 1, cfg.n_mels, n_frames],
        "output_activation": "sigmoid",
        "opset_version": opset_version,
        "best_val_macro_f1": ckpt.get("best_val_macro_f1"),
        "parity_max_abs_diff": max_abs_diff,
    }
    meta_path = output_onnx_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export BioSound AI PyTorch checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained .pt checkpoint.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "ml" / "checkpoints" / "biosound_v2.onnx",
        help="Destination ONNX file path.",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    meta = export_checkpoint_to_onnx(
        args.checkpoint,
        args.output,
        opset_version=args.opset,
        verify_parity=not args.skip_parity,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
