"""Fonctions de perte numériquement stables et termes de régularisation (L1 / L2)."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from src.activations import sigmoid


def bce_with_logits(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Binary Cross-Entropy stable calculée directement depuis les logits.

    Formule : mean(max(z, 0) - z * y + log(1 + exp(-|z|))) via np.logaddexp.
    Formes attendues : logits (1, N) et y_true (1, N).
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    loss_per_sample = np.maximum(z, 0.0) - z * y + np.logaddexp(0.0, -np.abs(z))
    return float(np.mean(loss_per_sample))


def bce_with_logits_grad(logits: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Gradient de la BCE moyenne par rapport aux logits z : (sigmoid(z) - y) / N."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    n_samples = z.shape[1]
    return (sigmoid(z) - y) / float(n_samples)


def regularization_loss(
    weights: Iterable[np.ndarray],
    l1: float = 0.0,
    l2: float = 0.0,
) -> float:
    """Calcule la pénalité de régularisation (L1 + 0.5 * L2) sur les poids uniquement."""
    reg = 0.0
    for w in weights:
        if l1 > 0.0:
            reg += float(l1) * float(np.sum(np.abs(w)))
        if l2 > 0.0:
            reg += 0.5 * float(l2) * float(np.sum(w * w))
    return float(reg)


def regularization_grad(w: np.ndarray, l1: float = 0.0, l2: float = 0.0) -> np.ndarray:
    """Gradient de la régularisation par rapport à une matrice de poids W."""
    grad = np.zeros_like(w, dtype=np.float64)
    if l1 > 0.0:
        grad += float(l1) * np.sign(w)
    if l2 > 0.0:
        grad += float(l2) * w
    return grad
