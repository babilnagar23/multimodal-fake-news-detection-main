"""Comprehensive binary classification and probability calibration metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_expected_calibration_error(y_true_binary: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Compute ECE and per-bin reliability statistics for binary probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_binary)
    bin_rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(y_prob[mask].mean())
        emp_acc = float(y_true_binary[mask].mean())
        ece += (count / max(n, 1)) * abs(avg_conf - emp_acc)
        bin_rows.append({
            "bin_low": round(float(lo), 2),
            "bin_high": round(float(hi), 2),
            "count": count,
            "mean_pred_prob": round(avg_conf, 4),
            "empirical_freq": round(emp_acc, 4),
        })
    return float(ece), bin_rows


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    fake_label: int = 0,
    real_label: int = 1,
) -> Dict[str, object]:
    """Compute comprehensive metrics given y_true in {0,1} and probs shape (N, 2) for [0, 1]."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    y_pred = np.where(probs[:, 1] >= 0.5, 1, 0)

    p_fake = probs[:, fake_label]
    p_real = probs[:, real_label]
    y_is_fake = (y_true == fake_label).astype(int)
    y_is_real = (y_true == real_label).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[fake_label, real_label])
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[fake_label, real_label],
        target_names=["Fake (0)", "Real (1)"],
        output_dict=True,
        zero_division=0,
    )

    ece_fake, cal_bins = compute_expected_calibration_error(y_is_fake, p_fake, n_bins=10)

    # Uncertain band coverage
    uncertain_mask = (p_fake >= 0.35) & (p_fake <= 0.65)
    confident_mask = ~uncertain_mask
    confident_acc = (
        float(accuracy_score(y_true[confident_mask], y_pred[confident_mask]))
        if confident_mask.any()
        else None
    )

    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_fake": float(precision_score(y_true, y_pred, pos_label=fake_label, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, pos_label=fake_label, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, pos_label=fake_label, zero_division=0)),
        "precision_real": float(precision_score(y_true, y_pred, pos_label=real_label, zero_division=0)),
        "recall_real": float(recall_score(y_true, y_pred, pos_label=real_label, zero_division=0)),
        "f1_real": float(f1_score(y_true, y_pred, pos_label=real_label, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_is_real, p_real)) if len(np.unique(y_true)) == 2 else None,
        "pr_auc_fake": float(average_precision_score(y_is_fake, p_fake)) if len(np.unique(y_true)) == 2 else None,
        "pr_auc_real": float(average_precision_score(y_is_real, p_real)) if len(np.unique(y_true)) == 2 else None,
        "brier_score": float(brier_score_loss(y_is_fake, p_fake)),
        "ece": float(ece_fake),
        "calibration_bins": cal_bins,
        "uncertain_rate": float(uncertain_mask.mean()),
        "confident_accuracy": confident_acc,
        "confusion_matrix_labels": ["Fake (0)", "Real (1)"],
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }
    return metrics
