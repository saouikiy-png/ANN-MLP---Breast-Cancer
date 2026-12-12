"""Métriques de classification binaire et critère de convergence."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from src.config import CONVERGENCE_REL_TOL


def compute_binary_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Calcule l'ensemble des métriques binaires (classe positive = 1 / Malin)."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_p = np.asarray(y_proba, dtype=np.float64).ravel()
    y_pred = (y_p >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    total = float(tn + fp + fn + tp)

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / float(tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    error_rate = 1.0 - accuracy

    # AUC et AP uniquement si les deux classes sont présentes dans y_true
    if len(np.unique(y_t)) == 2:
        auc_val = float(roc_auc_score(y_t, y_p))
        ap_val = float(average_precision_score(y_t, y_p))
    else:
        auc_val = float("nan")
        ap_val = float("nan")

    brier = float(brier_score_loss(y_t, y_p))

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "error_rate": float(error_rate),
        "auc": auc_val,
        "average_precision": ap_val,
        "brier_score": brier,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def compute_convergence_epoch(
    val_losses: Sequence[float],
    rel_tol: float = CONVERGENCE_REL_TOL,
) -> int:
    """Retourne la 1ère epoch (indexée à 1) où val_loss <= min(val_losses) * (1 + rel_tol)."""
    if len(val_losses) == 0:
        return 0
    arr = np.asarray(val_losses, dtype=np.float64)
    min_val = float(np.min(arr))
    threshold = min_val * (1.0 + rel_tol) if min_val > 1e-12 else 1e-6
    indices = np.where(arr <= threshold)[0]
    return int(indices[0] + 1) if len(indices) > 0 else int(len(arr))
