"""Validation numérique (gradient check), comparaison sklearn et tests unitaires du moteur NumPy."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np
from sklearn.neural_network import MLPClassifier

from src.ann import SingleLayerANN
from src.data import prepare_data
from src.losses import bce_with_logits, regularization_loss
from src.metrics import compute_binary_metrics
from src.mlp import MLP, count_mlp_parameters


def numerical_gradient_check(
    activation: str = "tanh",
    l1: float = 0.0,
    l2: float = 0.0,
    dropout_rate: float = 0.0,
    eps: float = 1e-6,
    seed: int = 42,
) -> float:
    """Vérifie les gradients analytiques (poids + biais, toutes couches) par différences finies."""
    rng = np.random.default_rng(seed)
    n_features, n_samples = 5, 8
    X_col = rng.normal(0.0, 1.0, size=(n_features, n_samples))
    y_col = rng.integers(0, 2, size=(1, n_samples)).astype(np.float64)

    model = MLP(
        n_features=n_features,
        hidden_layers=(6, 4),
        activation=activation,
        init_method="xavier",
        l1=l1,
        l2=l2,
        dropout_rate=dropout_rate,
        seed=seed,
    )

    # Pour ReLU/Leaky ReLU, décale légèrement les entrées/biais si un pré-activation z est trop proche de 0
    if activation in ("relu", "leaky_relu"):
        for b in model.biases[:-1]:
            b += 0.25

    fixed_masks: Optional[List[Optional[np.ndarray]]] = None
    if dropout_rate > 0.0:
        keep_prob = 1.0 - dropout_rate
        fixed_masks = [
            (rng.random((h, n_samples)) < keep_prob).astype(np.float64) / keep_prob
            for h in model.hidden_layers
        ] + [None]

    _, cache = model.forward_with_cache(
        X_col, training=(dropout_rate > 0.0), fixed_dropout_masks=fixed_masks
    )
    grad_w, grad_b = model.backward(cache, y_col)

    def _loss_fn() -> float:
        logits, _ = model.forward_with_cache(
            X_col, training=(dropout_rate > 0.0), fixed_dropout_masks=fixed_masks
        )
        return bce_with_logits(logits, y_col) + regularization_loss(
            model.weights, l1=model.l1, l2=model.l2
        )

    analytic_vec = np.concatenate(
        [g.ravel() for g in grad_w] + [g.ravel() for g in grad_b]
    )
    num_grads: List[np.ndarray] = []

    for tensor_list in (model.weights, model.biases):
        for tensor in tensor_list:
            num_g = np.zeros_like(tensor)
            it = np.nditer(tensor, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(tensor[idx])
                tensor[idx] = orig + eps
                lp = _loss_fn()
                tensor[idx] = orig - eps
                lm = _loss_fn()
                tensor[idx] = orig
                num_g[idx] = (lp - lm) / (2.0 * eps)
                it.iternext()
            num_grads.append(num_g)

    num_vec = np.concatenate([g.ravel() for g in num_grads])
    rel_err = float(
        np.linalg.norm(analytic_vec - num_vec)
        / (np.linalg.norm(analytic_vec) + np.linalg.norm(num_vec) + 1e-12)
    )
    return rel_err


def compare_with_sklearn_val() -> Dict[str, object]:
    """Compare le MLP NumPy à sklearn MLPClassifier sur une configuration proche (Validation uniquement)."""
    data = prepare_data()

    # MLP NumPy : (30 -> 32 -> 16 -> 1), ReLU, Adam, lr=0.001, batch_size=32, max_iter=150
    mlp_np = MLP(
        n_features=data.X_train.shape[1],
        hidden_layers=(32, 16),
        activation="relu",
        init_method="he",
        optimizer="adam",
        lr=0.001,
        batch_size=32,
        epochs=150,
        l2=1e-4,
        seed=42,
    )
    mlp_np.fit(data.X_train, data.y_train, data.X_val, data.y_val)
    proba_np = mlp_np.predict_proba(data.X_val)
    metrics_np = compute_binary_metrics(data.y_val, proba_np)

    # sklearn MLPClassifier : (32, 16), relu, adam, lr=0.001, batch_size=32, max_iter=150
    mlp_sk = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        batch_size=32,
        max_iter=150,
        alpha=1e-4,
        early_stopping=False,
        n_iter_no_change=150,
        random_state=42,
    )
    mlp_sk.fit(data.X_train, data.y_train)
    proba_sk = mlp_sk.predict_proba(data.X_val)[:, 1]
    metrics_sk = compute_binary_metrics(data.y_val, proba_sk)

    return {
        "numpy_mlp_val": metrics_np,
        "sklearn_mlp_val": metrics_sk,
        "notes_differences": [
            "Initialisation : He normal (NumPy) vs Glorot uniforme (sklearn).",
            "Régularisation L2 : pénalité absolue 0.5*l2*||W||^2 vs (alpha / N) * 0.5 * ||W||^2 dans sklearn.",
            "Critère d'arrêt : nombre fixe d'epochs (150) vs tolérance sur perte d'entraînement dans sklearn.",
        ],
    }


# ==================== TESTS PYTEST ====================


def test_parameter_counts_and_shapes() -> None:
    ann = SingleLayerANN(n_features=30, seed=42)
    assert ann.W.shape == (1, 30)
    assert ann.b.shape == (1, 1)
    assert ann.count_parameters() == 31

    mlp = MLP(n_features=30, hidden_layers=(32, 16), n_outputs=1, seed=42)
    expected = (30 * 32 + 32) + (32 * 16 + 16) + (16 * 1 + 1)
    assert mlp.count_parameters() == expected
    assert count_mlp_parameters((30, 32, 16, 1)) == expected


def test_numerical_gradients_all_configs() -> None:
    threshold = 1e-6
    assert numerical_gradient_check(activation="tanh") < threshold
    assert numerical_gradient_check(activation="sigmoid") < threshold
    assert numerical_gradient_check(activation="elu") < threshold
    assert numerical_gradient_check(activation="relu") < threshold
    assert numerical_gradient_check(activation="leaky_relu") < threshold
    assert numerical_gradient_check(activation="tanh", dropout_rate=0.3) < threshold
    assert numerical_gradient_check(activation="tanh", l2=0.05) < threshold
    assert numerical_gradient_check(activation="tanh", l1=0.05) < threshold


def test_loss_decreases_on_synthetic_data() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(80, 6))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.int64)

    ann = SingleLayerANN(n_features=6, lr=0.2, epochs=40, seed=7)
    hist_ann = ann.fit(X, y)
    assert hist_ann["train_loss"][-1] < hist_ann["train_loss"][0]

    mlp = MLP(n_features=6, hidden_layers=(12,), activation="tanh", optimizer="adam", lr=0.02, epochs=40, seed=7)
    hist_mlp = mlp.fit(X, y)
    assert hist_mlp["train_loss"][-1] < hist_mlp["train_loss"][0]


def test_reproducibility_same_seed() -> None:
    rng = np.random.default_rng(10)
    X = rng.normal(0.0, 1.0, size=(60, 8))
    y = rng.integers(0, 2, size=60)

    m1 = MLP(n_features=8, hidden_layers=(16,), dropout_rate=0.2, seed=123, epochs=15)
    m2 = MLP(n_features=8, hidden_layers=(16,), dropout_rate=0.2, seed=123, epochs=15)
    h1 = m1.fit(X, y)
    h2 = m2.fit(X, y)

    assert np.allclose(h1["train_loss"], h2["train_loss"], atol=0.0, rtol=0.0)
    assert np.array_equal(m1.predict_proba(X), m2.predict_proba(X))


def test_dropout_disabled_at_inference() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(0.0, 1.0, size=(40, 10))
    mlp = MLP(n_features=10, hidden_layers=(20, 10), dropout_rate=0.5, seed=5)
    p1 = mlp.predict_proba(X)
    p2 = mlp.predict_proba(X)
    assert np.array_equal(p1, p2)


def test_early_stopping_restores_best_weights() -> None:
    rng = np.random.default_rng(99)
    X_tr = rng.normal(0.0, 1.0, size=(50, 10))
    y_tr = rng.integers(0, 2, size=50)
    X_val = rng.normal(0.0, 1.0, size=(30, 10))
    y_val = rng.integers(0, 2, size=30)

    mlp = MLP(
        n_features=10,
        hidden_layers=(32,),
        optimizer="adam",
        lr=0.05,
        epochs=100,
        early_stopping=True,
        patience=5,
        min_delta=1e-4,
        seed=99,
    )
    hist = mlp.fit(X_tr, y_tr, X_val, y_val)
    assert mlp.best_epoch is not None
    final_val_loss, _ = mlp.compute_losses(X_val, y_val)
    assert np.isclose(final_val_loss, hist["val_loss"][mlp.best_epoch - 1], atol=1e-12)


def test_zero_init_preserves_symmetry() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(50, 6))
    y = rng.integers(0, 2, size=50)

    mlp = MLP(
        n_features=6,
        hidden_layers=(8, 4),
        activation="tanh",
        init_method="zero",
        optimizer="sgd",
        lr=0.1,
        epochs=15,
        seed=42,
        track_w1_symmetry=True,
    )
    hist = mlp.fit(X, y)
    assert all(diff == 0.0 for diff in hist["max_row_diff_W1"])


def test_sgd_vs_momentum_differs() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(60, 8))
    y = (X[:, 0] > 0.0).astype(np.int64)

    m_sgd = MLP(n_features=8, hidden_layers=(12,), optimizer="sgd", lr=0.1, momentum=0.9, epochs=10, seed=11)
    m_mom = MLP(n_features=8, hidden_layers=(12,), optimizer="sgd_momentum", lr=0.1, momentum=0.9, epochs=10, seed=11)

    assert m_sgd.optimizer.momentum == 0.0
    assert m_mom.optimizer.momentum == 0.9

    h_sgd = m_sgd.fit(X, y)
    h_mom = m_mom.fit(X, y)
    assert not np.allclose(h_sgd["train_loss"], h_mom["train_loss"])


if __name__ == "__main__":
    grad_errors = {
        "tanh": numerical_gradient_check(activation="tanh"),
        "sigmoid": numerical_gradient_check(activation="sigmoid"),
        "elu": numerical_gradient_check(activation="elu"),
        "relu": numerical_gradient_check(activation="relu"),
        "leaky_relu": numerical_gradient_check(activation="leaky_relu"),
        "tanh_dropout_0.3": numerical_gradient_check(activation="tanh", dropout_rate=0.3),
        "tanh_l2_0.05": numerical_gradient_check(activation="tanh", l2=0.05),
        "tanh_l1_0.05": numerical_gradient_check(activation="tanh", l1=0.05),
    }
    sk_cmp = compare_with_sklearn_val()
    out = {
        "gradient_check_threshold": 1e-6,
        "gradient_check_relative_errors": grad_errors,
        "sklearn_comparison_val": sk_cmp,
    }
    from src.config import RESULTS_DIR

    with open(RESULTS_DIR / "phase2_validation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
