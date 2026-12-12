"""ANN à une seule couche entraînable en NumPy (float64), inspiré du code de cours corrigé."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np

from src.activations import sigmoid
from src.init import init_layer_params
from src.losses import bce_with_logits, bce_with_logits_grad


class SingleLayerANN:
    """Réseau de neurones sans couche cachée : z = W @ x + b, y_hat = sigmoid(z).

    Formes des paramètres :
    - W : (n_outputs, n_features) = (1, D)
    - b : (n_outputs, 1) = (1, 1)
    """

    def __init__(
        self,
        n_features: int,
        n_outputs: int = 1,
        lr: float = 0.1,
        epochs: int = 200,
        batch_size: Optional[int] = None,
        init_method: str = "xavier",
        init_std: float = 0.01,
        seed: int = 42,
    ) -> None:
        self.n_features = int(n_features)
        self.n_outputs = int(n_outputs)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = batch_size
        self.init_method = init_method
        self.init_std = float(init_std)
        self.seed = int(seed)

        self.rng = np.random.default_rng(self.seed)
        self.W, self.b = init_layer_params(
            n_out=self.n_outputs,
            n_in=self.n_features,
            method=self.init_method,
            rng=self.rng,
            init_std=self.init_std,
        )
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "epoch_time": [],
        }

    def count_parameters(self) -> int:
        """Retourne le nombre total de paramètres entraînables (31 pour 30 entrées)."""
        return int(self.W.size + self.b.size)

    def _logits(self, X_col: np.ndarray) -> np.ndarray:
        """Calcule les logits Z = W @ X_col + b. Forme : (1, N)."""
        return self.W @ X_col + self.b

    def output(self, X: np.ndarray) -> np.ndarray:
        """Calcule les probabilités prédites (équivalent corrigé de Output). Forme : (N,)."""
        X_col = np.asarray(X, dtype=np.float64).T  # (D, N)
        return sigmoid(self._logits(X_col)).ravel()

    def compute_cost(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calcule la BCE numériquement stable à partir des logits (équivalent de ComputeCost)."""
        X_col = np.asarray(X, dtype=np.float64).T  # (D, N)
        y_col = np.asarray(y, dtype=np.float64).reshape(1, -1)  # (1, N)
        return bce_with_logits(self._logits(X_col), y_col)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Retourne les probabilités de la classe positive (Malin = 1)."""
        return self.output(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Retourne les étiquettes binaires {0, 1}."""
        return (self.predict_proba(X) >= float(threshold)).astype(np.int64)

    def accuracy(self, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> float:
        """Calcule l'exactitude (accuracy)."""
        y_true = np.asarray(y, dtype=np.int64).ravel()
        return float(np.mean(self.predict(X, threshold=threshold) == y_true))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, List[float]]:
        """Entraîne l'ANN par descente de gradient (full-batch ou mini-batch)."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        n_samples = X_tr.shape[0]
        bs = n_samples if self.batch_size is None else int(self.batch_size)

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "epoch_time": [],
        }

        for _ in range(self.epochs):
            t0 = time.perf_counter()
            perm = self.rng.permutation(n_samples)

            for start in range(0, n_samples, bs):
                batch_idx = perm[start : start + bs]
                X_b = X_tr[batch_idx].T  # (D, B)
                y_b = y_tr[batch_idx].reshape(1, -1)  # (1, B)

                z_b = self._logits(X_b)  # (1, B)
                dz = bce_with_logits_grad(z_b, y_b)  # (1, B) : (sigmoid(z) - y) / B

                # Règle de mise à jour vectorisée : W <- W - lr * (1/B)(f - y) X^T
                grad_W = dz @ X_b.T  # (1, D)
                grad_b = np.sum(dz, axis=1, keepdims=True)  # (1, 1)

                self.W -= self.lr * grad_W
                self.b -= self.lr * grad_b

            dt = time.perf_counter() - t0
            self.history["epoch_time"].append(float(dt))
            self.history["train_loss"].append(self.compute_cost(X_tr, y_tr))
            self.history["train_acc"].append(self.accuracy(X_tr, y_tr))

            if X_val is not None and y_val is not None:
                self.history["val_loss"].append(self.compute_cost(X_val, y_val))
                self.history["val_acc"].append(self.accuracy(X_val, y_val))

        return self.history
