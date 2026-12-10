"""Training CLI for BioSound AI models (Colab / Kaggle GPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.src.config import REPO_ROOT, load_dsp_config, load_species_catalog
from ml.src.dataset import BioSoundDataset, mixup_batch
from ml.src.evaluate import compute_multilabel_metrics, save_experiment_report
from ml.src.models import build_model


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run inference over a DataLoader and return `(y_true, y_prob, mean_bce_loss)`."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    losses: list[float] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.sigmoid(logits)
        losses.append(float(loss.item()))
        all_targets.append(y.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0, 0), dtype=np.float32)
    y_prob = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, 0), dtype=np.float32)
    return y_true, y_prob, float(np.mean(losses)) if losses else 0.0


def train_model(
    *,
    splits_dir: Path,
    arch: str = "efficientnet_b0",
    run_name: str | None = None,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    mixup_alpha: float = 0.4,
    pretrained: bool = True,
    num_workers: int = 2,
    checkpoint_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Train a multi-label classifier with `BCEWithLogitsLoss`, save best checkpoint & metrics."""
    cfg = load_dsp_config()
    catalog = load_species_catalog()
    _set_seed(cfg.random_seed)

    resolved_run = run_name or arch
    ckpt_dir = checkpoint_dir or (REPO_ROOT / "ml" / "checkpoints")
    exp_dir = experiments_dir or (REPO_ROOT / "ml" / "experiments")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_ds = BioSoundDataset(splits_dir / "train.csv", cfg=cfg, catalog=catalog, augment=True)
    val_ds = BioSoundDataset(splits_dir / "val.csv", cfg=cfg, catalog=catalog, augment=False)
    test_ds = BioSoundDataset(splits_dir / "test.csv", cfg=cfg, catalog=catalog, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(arch, num_classes=catalog.num_classes, pretrained=pretrained).to(device)

    # Multi-label sigmoid objective (never CrossEntropyLoss).
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_ckpt_path = ckpt_dir / f"{resolved_run}.pt"
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if mixup_alpha > 0.0:
                x, y = mixup_batch(x, y, alpha=mixup_alpha)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.item()))

        scheduler.step()

        y_val_true, y_val_prob, val_loss = predict_dataset(model, val_loader, device)
        val_metrics = compute_multilabel_metrics(
            y_val_true,
            y_val_prob,
            catalog,
            threshold=cfg.default_confidence_threshold,
        )
        epoch_row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(train_losses)) if train_losses else 0.0, 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_mAP": float(val_metrics["mAP"]),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
        }
        history.append(epoch_row)
        print(json.dumps(epoch_row))

        if epoch_row["val_macro_f1"] >= best_val_f1:
            best_val_f1 = epoch_row["val_macro_f1"]
            torch.save(
                {
                    "arch": arch,
                    "run_name": resolved_run,
                    "num_classes": catalog.num_classes,
                    "epoch": epoch,
                    "best_val_macro_f1": best_val_f1,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )

    # Evaluate the best checkpoint on the held-out test split.
    best_state = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])
    y_test_true, y_test_prob, test_loss = predict_dataset(model, test_loader, device)
    test_metrics = compute_multilabel_metrics(
        y_test_true,
        y_test_prob,
        catalog,
        threshold=cfg.default_confidence_threshold,
    )
    test_metrics["test_loss"] = round(test_loss, 4)

    report_path = save_experiment_report(
        exp_dir / f"{resolved_run}.json",
        run_name=resolved_run,
        arch=arch,
        history=history,
        test_metrics=test_metrics,
        extra={
            "best_val_macro_f1": best_val_f1,
            "checkpoint_path": str(best_ckpt_path),
            "epochs": epochs,
            "batch_size": batch_size,
            "mixup_alpha": mixup_alpha,
        },
    )
    return {
        "run_name": resolved_run,
        "arch": arch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "checkpoint_path": str(best_ckpt_path),
        "report_path": str(report_path),
    }


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train BioSound AI CNN or EfficientNet-B0 model.")
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "processed" / "splits",
        help="Directory containing train.csv, val.csv, test.csv.",
    )
    parser.add_argument("--arch", choices=["cnn_baseline", "efficientnet_b0"], default="efficientnet_b0")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = train_model(
        splits_dir=args.splits_dir,
        arch=args.arch,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        mixup_alpha=args.mixup_alpha,
        pretrained=not args.no_pretrained,
        num_workers=args.num_workers,
    )
    print(json.dumps({"report_path": summary["report_path"], "test_macro_f1": summary["test_metrics"]["macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
