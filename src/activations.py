"""Fonctions d'activation et leurs dérivées en float64."""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

ActivationFn = Callable[[np.ndarray], np.ndarray]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoïde numériquement stable : 1 / (1 + exp(-z))."""
    z = np.asarray(z, dtype=np.float64)
    pos_mask = z >= 0
    neg_mask = ~pos_mask
    out = np.empty_like(z, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))
    exp_z = np.exp(z[neg_mask])
    out[neg_mask] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    """Dérivée de la sigmoïde par rapport à z : s(z) * (1 - s(z))."""
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh(z: np.ndarray) -> np.ndarray:
    """Tangente hyperbolique."""
    return np.tanh(np.asarray(z, dtype=np.float64))


def tanh_derivative(z: np.ndarray) -> np.ndarray:
    """Dérivée de tanh par rapport à z : 1 - tanh(z)^2."""
    t = np.tanh(np.asarray(z, dtype=np.float64))
    return 1.0 - t * t


def relu(z: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit : max(0, z)."""
    return np.maximum(0.0, np.asarray(z, dtype=np.float64))


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Dérivée de ReLU (sous-gradient 0 en z=0)."""
    z = np.asarray(z, dtype=np.float64)
    return (z > 0.0).astype(np.float64)


def leaky_relu(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Leaky ReLU : z si z > 0 sinon alpha * z."""
    z = np.asarray(z, dtype=np.float64)
    return np.where(z > 0.0, z, alpha * z)


def leaky_relu_derivative(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Dérivée de Leaky ReLU : 1 si z > 0 sinon alpha."""
    z = np.asarray(z, dtype=np.float64)
    return np.where(z > 0.0, 1.0, float(alpha))


def elu(z: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Exponential Linear Unit : z si z > 0 sinon alpha * (exp(z) - 1)."""
    z = np.asarray(z, dtype=np.float64)
    return np.where(z > 0.0, z, alpha * np.expm1(np.clip(z, -500.0, 0.0)))


def elu_derivative(z: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Dérivée de ELU : 1 si z > 0 sinon alpha * exp(z)."""
    z = np.asarray(z, dtype=np.float64)
    return np.where(z > 0.0, 1.0, alpha * np.exp(np.clip(z, -500.0, 0.0)))


def linear(z: np.ndarray) -> np.ndarray:
    """Activation identité (linéaire)."""
    return np.asarray(z, dtype=np.float64)


def linear_derivative(z: np.ndarray) -> np.ndarray:
    """Dérivée de l'activation linéaire : 1 partout."""
    return np.ones_like(z, dtype=np.float64)


def get_activation(name: str, alpha: float | None = None) -> Tuple[ActivationFn, ActivationFn]:
    """Retourne le couple (fonction, dérivée) pour l'activation demandée."""
    key = name.strip().lower()
    if key == "sigmoid":
        return sigmoid, sigmoid_derivative
    if key == "tanh":
        return tanh, tanh_derivative
    if key == "relu":
        return relu, relu_derivative
    if key in ("leaky_relu", "leaky relu", "lrelu"):
        a = 0.01 if alpha is None else float(alpha)
        return (lambda z: leaky_relu(z, alpha=a)), (lambda z: leaky_relu_derivative(z, alpha=a))
    if key == "elu":
        a = 1.0 if alpha is None else float(alpha)
        return (lambda z: elu(z, alpha=a)), (lambda z: elu_derivative(z, alpha=a))
    if key in ("linear", "identite", "identity"):
        return linear, linear_derivative
    raise ValueError(f"Activation inconnue : {name}")
