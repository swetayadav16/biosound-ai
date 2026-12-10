"""Multi-label evaluation metrics, confusion matrix, and experiment JSON logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from ml.src.config import SpeciesCatalog


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    catalog: SpeciesCatalog,
    *,
    threshold: float = 0.4,
) -> dict[str, Any]:
    """Compute Macro-F1, Micro-F1, mAP, per-class metrics, and top-1 confusion matrix."""
    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_prob={y_prob.shape}")

    y_bin_true = (y_true >= 0.5).astype(np.int32)
    y_pred = (y_prob >= threshold).astype(np.int32)

    support_mask = y_bin_true.sum(axis=0) > 0
    prec, rec, f1, support = precision_recall_fscore_support(
        y_bin_true,
        y_pred,
        average=None,
        zero_division=0,
    )

    per_class: list[dict[str, Any]] = []
    valid_aps: list[float] = []
    valid_f1s: list[float] = []

    for sp in catalog.classes:
        idx = sp.index
        sup = int(support[idx])
        ap: float | None = None
        if 0 < sup < len(y_bin_true):
            ap = round(float(average_precision_score(y_bin_true[:, idx], y_prob[:, idx])), 4)
            valid_aps.append(ap)
        if sup > 0:
            valid_f1s.append(float(f1[idx]))

        per_class.append(
            {
                "index": idx,
                "ebird_code": sp.ebird_code,
                "common_name": sp.common_name,
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "average_precision": ap,
                "support": sup,
            }
        )

    macro_f1_present = float(np.mean(valid_f1s)) if valid_f1s else 0.0
    macro_f1_all = float(f1_score(y_bin_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_bin_true, y_pred, average="micro", zero_division=0))
    mean_ap = float(np.mean(valid_aps)) if valid_aps else 0.0

    # Top-1 primary-label confusion matrix for diagnostic plotting in ML Lab.
    true_top1 = np.argmax(y_bin_true, axis=1)
    pred_top1 = np.argmax(y_prob, axis=1)
    all_indices = [sp.index for sp in catalog.classes]
    cm = confusion_matrix(true_top1, pred_top1, labels=all_indices)

    return {
        "threshold": threshold,
        "macro_f1": round(macro_f1_present, 4),
        "macro_f1_all_classes": round(macro_f1_all, 4),
        "micro_f1": round(micro_f1, 4),
        "mAP": round(mean_ap, 4),
        "num_samples": int(len(y_bin_true)),
        "active_classes": int(support_mask.sum()),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [sp.ebird_code for sp in catalog.classes],
            "common_names": [sp.common_name for sp in catalog.classes],
            "matrix": cm.tolist(),
        },
    }


def save_experiment_report(
    output_path: Path,
    *,
    run_name: str,
    arch: str,
    history: list[dict[str, float]],
    test_metrics: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist structured training + test evaluation metrics for the ML Lab UI."""
    payload: dict[str, Any] = {
        "run_name": run_name,
        "arch": arch,
        "loss": "BCEWithLogitsLoss",
        "history": history,
        "test_metrics": test_metrics,
    }
    if extra:
        payload.update(extra)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
