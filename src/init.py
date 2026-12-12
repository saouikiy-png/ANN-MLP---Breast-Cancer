"""Méthodes d'initialisation des poids et biais en float64."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def init_layer_params(
    n_out: int,
    n_in: int,
    method: str,
    rng: np.random.Generator,
    init_std: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialise W de forme (n_out, n_in) et b de forme (n_out, 1) en float64.

    Méthodes supportées :
    - 'zero' : W = 0, b = 0 (expérience de contrôle / problème de symétrie)
    - 'random' : N(0, init_std^2), par défaut init_std=0.01
    - 'xavier' / 'xavier_normal' / 'glorot_normal' : N(0, 2 / (n_in + n_out))
    - 'xavier_uniform' / 'glorot_uniform' : U(-sqrt(6 / (n_in + n_out)), +sqrt(6 / (n_in + n_out)))
    - 'he' / 'he_normal' : N(0, 2 / n_in)
    - 'he_uniform' : U(-sqrt(6 / n_in), +sqrt(6 / n_in))
    """
    key = method.strip().lower()
    if key == "zero":
        w = np.zeros((n_out, n_in), dtype=np.float64)
    elif key == "random":
        w = rng.normal(0.0, float(init_std), size=(n_out, n_in)).astype(np.float64)
    elif key in ("xavier", "xavier_normal", "glorot", "glorot_normal"):
        std = np.sqrt(2.0 / float(n_in + n_out))
        w = rng.normal(0.0, std, size=(n_out, n_in)).astype(np.float64)
    elif key in ("xavier_uniform", "glorot_uniform"):
        limit = np.sqrt(6.0 / float(n_in + n_out))
        w = rng.uniform(-limit, limit, size=(n_out, n_in)).astype(np.float64)
    elif key in ("he", "he_normal"):
        std = np.sqrt(2.0 / float(n_in))
        w = rng.normal(0.0, std, size=(n_out, n_in)).astype(np.float64)
    elif key == "he_uniform":
        limit = np.sqrt(6.0 / float(n_in))
        w = rng.uniform(-limit, limit, size=(n_out, n_in)).astype(np.float64)
    else:
        raise ValueError(f"Méthode d'initialisation inconnue : {method}")

    b = np.zeros((n_out, 1), dtype=np.float64)
    return w, b
