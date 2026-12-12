"""Perceptron Multicouche (MLP) configurable from scratch en NumPy (float64)."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.activations import get_activation, sigmoid
from src.init import init_layer_params
from src.losses import (
    bce_with_logits,
    bce_with_logits_grad,
    regularization_grad,
    regularization_loss,
)
from src.optimizers import create_optimizer


def count_mlp_parameters(layer_sizes: Sequence[int]) -> int:
    """Calcule le nombre total de paramètres (poids + biais) d'une architecture."""
    total = 0
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        total += int(n_in) * int(n_out) + int(n_out)
    return total


class MLP:
    """Perceptron Multicouche (MLP) pour classification binaire (sortie logits + sigmoïde).

    Convention de formes (avec X_col de forme (n_features, N)) :
    - W[l] : (layer_sizes[l+1], layer_sizes[l])
    - b[l] : (layer_sizes[l+1], 1)

    Note sur la perte dans l'historique :
    - 'train_loss' / 'val_loss' : BCE pure sur les données (sans terme de régularisation).
    - 'train_total_loss' : BCE sur les données + pénalité L1/L2 sur les poids.
    """

    def __init__(
        self,
        n_features: int,
        hidden_layers: Sequence[int] = (32, 16),
        n_outputs: int = 1,
        activation: str = "relu",
        activation_alpha: Optional[float] = None,
        init_method: str = "he",
        init_std: float = 0.01,
        optimizer: str = "adam",
        lr: float = 0.001,
        momentum: float = 0.9,
        batch_size: Optional[int] = 32,
        epochs: int = 100,
        l1: float = 0.0,
        l2: float = 0.0,
        dropout_rate: float = 0.0,
        early_stopping: bool = False,
        patience: int = 15,
        min_delta: float = 1e-4,
        seed: int = 42,
        track_w1_symmetry: bool = False,
    ) -> None:
        self.n_features = int(n_features)
        self.hidden_layers = tuple(int(h) for h in hidden_layers)
        self.n_outputs = int(n_outputs)
        self.layer_sizes = (self.n_features, *self.hidden_layers, self.n_outputs)

        self.activation_name = activation
        self.activation_alpha = activation_alpha
        self.act_fn, self.act_dfn = get_activation(activation, alpha=activation_alpha)

        self.init_method = init_method
        self.init_std = float(init_std)
        self.optimizer_name = optimizer
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.batch_size = batch_size
        self.epochs = int(epochs)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.dropout_rate = float(dropout_rate)
        self.early_stopping = bool(early_stopping)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.seed = int(seed)
        self.track_w1_symmetry = bool(track_w1_symmetry)

        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError("dropout_rate doit appartenir à [0, 1[.")

        self.rng = np.random.default_rng(self.seed)
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            w, b = init_layer_params(
                n_out=n_out,
                n_in=n_in,
                method=self.init_method,
                rng=self.rng,
                init_std=self.init_std,
            )
            self.weights.append(w)
            self.biases.append(b)

        self.optimizer = create_optimizer(
            self.optimizer_name,
            lr=self.lr,
            momentum=self.momentum,
        )
        self.best_epoch: Optional[int] = None
        self.stopped_epoch: Optional[int] = None
        self.history: Dict[str, List[float]] = {}

    def count_parameters(self) -> int:
        """Retourne le nombre total de paramètres entraînables."""
        return count_mlp_parameters(self.layer_sizes)

    def _max_row_diff_w1(self) -> float:
        """Écart maximal (norme infinie) entre les lignes de la 1ère couche W1."""
        w1 = self.weights[0]
        if w1.shape[0] < 2:
            return 0.0
        diffs = np.abs(w1[:, None, :] - w1[None, :, :])
        return float(np.max(diffs))

    def forward_with_cache(
        self,
        X_col: np.ndarray,
        training: bool = False,
        fixed_dropout_masks: Optional[List[Optional[np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Propagation avant complète retournant les logits et le cache pour la rétropropagation."""
        a = np.asarray(X_col, dtype=np.float64)
        a_list: List[np.ndarray] = [a]
        z_list: List[np.ndarray] = []
        masks: List[Optional[np.ndarray]] = []

        n_layers = len(self.weights)
        for idx, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = w @ a + b
            z_list.append(z)
            is_hidden = idx < (n_layers - 1)
            if is_hidden:
                a = self.act_fn(z)
                if self.dropout_rate > 0.0 and training:
                    if fixed_dropout_masks is not None and fixed_dropout_masks[idx] is not None:
                        mask = fixed_dropout_masks[idx]
                    else:
                        keep_prob = 1.0 - self.dropout_rate
                        mask = (self.rng.random(a.shape) < keep_prob).astype(np.float64) / keep_prob
                    a = a * mask
                    masks.append(mask)
                else:
                    masks.append(None)
            else:
                # Couche de sortie : logits linéaires (sigmoid appliquée dans la perte / prédiction)
                a = z
                masks.append(None)
            a_list.append(a)

        cache: Dict[str, object] = {
            "a_list": a_list,
            "z_list": z_list,
            "masks": masks,
        }
        return a, cache

    def backward(
        self,
        cache: Dict[str, object],
        y_col: np.ndarray,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Rétropropagation complète retournant (grad_weights, grad_biases)."""
        a_list: List[np.ndarray] = cache["a_list"]  # type: ignore[assignment]
        z_list: List[np.ndarray] = cache["z_list"]  # type: ignore[assignment]
        masks: List[Optional[np.ndarray]] = cache["masks"]  # type: ignore[assignment]

        n_layers = len(self.weights)
        grad_w: List[np.ndarray] = [np.empty_like(w) for w in self.weights]
        grad_b: List[np.ndarray] = [np.empty_like(b) for b in self.biases]

        # Gradient de la BCE par rapport aux logits de sortie
        dz = bce_with_logits_grad(z_list[-1], y_col)

        for idx in range(n_layers - 1, -1, -1):
            a_prev = a_list[idx]
            gw = dz @ a_prev.T + regularization_grad(self.weights[idx], l1=self.l1, l2=self.l2)
            gb = np.sum(dz, axis=1, keepdims=True)
            grad_w[idx] = gw
            grad_b[idx] = gb

            if idx > 0:
                da_prev = self.weights[idx].T @ dz
                mask_prev = masks[idx - 1]
                if mask_prev is not None:
                    da_prev = da_prev * mask_prev
                dz = da_prev * self.act_dfn(z_list[idx - 1])

        return grad_w, grad_b

    def compute_losses(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """Retourne (data_loss, total_loss) en mode inférence (Dropout inactif)."""
        X_col = np.asarray(X, dtype=np.float64).T
        y_col = np.asarray(y, dtype=np.float64).reshape(1, -1)
        logits, _ = self.forward_with_cache(X_col, training=False)
        data_loss = bce_with_logits(logits, y_col)
        reg_loss = regularization_loss(self.weights, l1=self.l1, l2=self.l2)
        return data_loss, data_loss + reg_loss

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Prédit les probabilités en mode inférence (Dropout désactivé)."""
        X_col = np.asarray(X, dtype=np.float64).T
        logits, _ = self.forward_with_cache(X_col, training=False)
        return sigmoid(logits).ravel()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Prédit les étiquettes binaires {0, 1}."""
        return (self.predict_proba(X) >= float(threshold)).astype(np.int64)

    def accuracy(self, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> float:
        """Calcule l'exactitude (accuracy)."""
        y_true = np.asarray(y, dtype=np.int64).ravel()
        return float(np.mean(self.predict(X, threshold=threshold) == y_true))

    def get_weights_copy(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Retourne une copie profonde des poids et biais."""
        return [w.copy() for w in self.weights], [b.copy() for b in self.biases]

    def set_weights(self, weights: List[np.ndarray], biases: List[np.ndarray]) -> None:
        """Restaure les poids et biais."""
        self.weights = [w.copy() for w in weights]
        self.biases = [b.copy() for b in biases]

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, List[float]]:
        """Entraîne le MLP par mini-batchs avec suivi complet et Early Stopping optionnel."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        n_samples = X_tr.shape[0]
        bs = n_samples if self.batch_size is None else min(int(self.batch_size), n_samples)

        self.history = {
            "train_loss": [],
            "train_total_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "epoch_time": [],
        }
        if self.track_w1_symmetry:
            self.history["max_row_diff_W1"] = [self._max_row_diff_w1()]

        best_val_loss = float("inf")
        best_weights: Optional[Tuple[List[np.ndarray], List[np.ndarray]]] = None
        wait = 0
        self.best_epoch = None
        self.stopped_epoch = None

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            perm = self.rng.permutation(n_samples)

            for start in range(0, n_samples, bs):
                batch_idx = perm[start : start + bs]
                X_b = X_tr[batch_idx].T  # (D, B)
                y_b = y_tr[batch_idx].reshape(1, -1)  # (1, B)

                _, cache = self.forward_with_cache(X_b, training=True)
                grad_w, grad_b = self.backward(cache, y_b)
                self.optimizer.step(self.weights + self.biases, grad_w + grad_b)

            dt = time.perf_counter() - t0
            tr_data_loss, tr_total_loss = self.compute_losses(X_tr, y_tr)
            tr_acc = self.accuracy(X_tr, y_tr)

            self.history["epoch_time"].append(float(dt))
            self.history["train_loss"].append(tr_data_loss)
            self.history["train_total_loss"].append(tr_total_loss)
            self.history["train_acc"].append(tr_acc)

            if self.track_w1_symmetry:
                self.history["max_row_diff_W1"].append(self._max_row_diff_w1())

            if X_val is not None and y_val is not None:
                val_data_loss, _ = self.compute_losses(X_val, y_val)
                val_acc = self.accuracy(X_val, y_val)
                self.history["val_loss"].append(val_data_loss)
                self.history["val_acc"].append(val_acc)

                if self.early_stopping:
                    if val_data_loss < best_val_loss - self.min_delta:
                        best_val_loss = val_data_loss
                        best_weights = self.get_weights_copy()
                        self.best_epoch = epoch
                        wait = 0
                    else:
                        wait += 1
                        if wait >= self.patience:
                            self.stopped_epoch = epoch
                            break

        if self.early_stopping and best_weights is not None:
            self.set_weights(*best_weights)

        return self.history
