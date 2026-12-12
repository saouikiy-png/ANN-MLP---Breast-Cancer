"""Vérifications complémentaires Phases 5 et 6 (XOR détaillé, D6 entraînement 3 couches, L1/L2)."""

from __future__ import annotations

import json
import math
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import EXPERIMENT_SEEDS, RESULTS_DIR
from src.data import prepare_data
from src.mlp import MLP


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(center - half, 4), round(center + half, 4)]


def run_checks() -> Dict[str, object]:
    data = prepare_data()

    # 1. Table L1/L2 étendue depuis part_c4_regularization_val.csv
    df_reg = pd.read_csv(RESULTS_DIR / "part_c4_regularization_val.csv")
    reg_cols = ["config", "train_loss_mean", "val_loss_mean", "gap_val_train_mean", "f1_mean", "auc_mean", "sparsity_lt_1e3_mean"]
    reg_table = df_reg[reg_cols].to_dict(orient="records")

    # 2. XOR 4 points : modèle linéaire sur 5 seeds + probabilités prédites
    X_xor4 = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor4 = np.array([0, 1, 1, 0], dtype=np.int64)

    lin_xor_seeds = []
    for seed in EXPERIMENT_SEEDS:
        m = MLP(n_features=2, hidden_layers=(), optimizer="adam", lr=0.05, batch_size=4, epochs=400, seed=seed)
        m.fit(X_xor4, y_xor4)
        probs = m.predict_proba(X_xor4)
        acc = float(np.mean((probs >= 0.5).astype(int) == y_xor4))
        lin_xor_seeds.append({"seed": seed, "acc": acc, "probs": [round(float(p), 4) for p in probs]})

    # XOR bruité : 200 train + 200 évaluation distincte
    rng = np.random.default_rng(42)
    idx_tr = rng.integers(0, 4, size=200)
    X_n_tr = X_xor4[idx_tr] + rng.normal(0.0, 0.18, size=(200, 2))
    y_n_tr = y_xor4[idx_tr]

    idx_ev = rng.integers(0, 4, size=200)
    X_n_ev = X_xor4[idx_ev] + rng.normal(0.0, 0.18, size=(200, 2))
    y_n_ev = y_xor4[idx_ev]

    m_lin_n = MLP(n_features=2, hidden_layers=(), optimizer="adam", lr=0.05, batch_size=32, epochs=300, seed=42)
    m_lin_n.fit(X_n_tr, y_n_tr)
    p_lin_tr = m_lin_n.predict_proba(X_n_tr)
    p_lin_ev = m_lin_n.predict_proba(X_n_ev)
    k_lin_tr = int(np.sum((p_lin_tr >= 0.5) == y_n_tr))
    k_lin = int(np.sum((p_lin_ev >= 0.5) == y_n_ev))
    k_lin_inv = int(np.sum((p_lin_ev < 0.5) == y_n_ev))

    m_mlp_n = MLP(n_features=2, hidden_layers=(4,), activation="tanh", init_method="xavier", optimizer="adam", lr=0.05, batch_size=32, epochs=400, seed=42)
    m_mlp_n.fit(X_n_tr, y_n_tr)
    k_mlp_tr = int(np.sum(m_mlp_n.predict(X_n_tr) == y_n_tr))
    k_mlp = int(np.sum(m_mlp_n.predict(X_n_ev) == y_n_ev))

    # 3. D6 : Entraînement réel du réseau à 3 couches (64, 32, 16) avec random vs He (5 seeds)
    d6_train = []
    for init_m in ["random", "he"]:
        vls, accs, eps = [], [], []
        for seed in EXPERIMENT_SEEDS:
            m = MLP(
                n_features=data.X_train.shape[1],
                hidden_layers=(64, 32, 16),
                activation="relu",
                init_method=init_m,
                init_std=0.01,
                optimizer="adam",
                lr=0.001,
                batch_size=32,
                epochs=300,
                early_stopping=True,
                patience=20,
                min_delta=1e-4,
                seed=seed,
            )
            hist = m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            best_ep = m.best_epoch if m.best_epoch is not None else len(hist["val_loss"])
            vls.append(hist["val_loss"][best_ep - 1])
            accs.append(m.accuracy(data.X_val, data.y_val))
            eps.append(len(hist["val_loss"]))
        d6_train.append(
            {
                "init_method": init_m,
                "val_loss_mean": float(np.mean(vls)),
                "val_loss_std": float(np.std(vls, ddof=1)),
                "val_acc_mean": float(np.mean(accs)),
                "epochs_run_mean": float(np.mean(eps)),
            }
        )

    out = {
        "l1_l2_table": reg_table,
        "xor4_linear_5seeds": lin_xor_seeds,
        "xor_noisy_200_200": {
            "n_train": 200,
            "n_eval": 200,
            "max_achievable_linear_acc": 0.75,
            "linear_train_acc": k_lin_tr / 200.0,
            "linear_eval_correct": k_lin,
            "linear_eval_acc": k_lin / 200.0,
            "linear_eval_inverted_acc": k_lin_inv / 200.0,
            "linear_eval_proba_range": [round(float(p_lin_ev.min()), 4), round(float(p_lin_ev.max()), 4)],
            "linear_wilson_95ci": _wilson_ci(k_lin, 200),
            "mlp4_train_acc": k_mlp_tr / 200.0,
            "mlp4_eval_correct": k_mlp,
            "mlp4_eval_acc": k_mlp / 200.0,
            "mlp4_wilson_95ci": _wilson_ci(k_mlp, 200),
        },
        "d6_3hidden_training_val": d6_train,
    }
    with open(RESULTS_DIR / "part_d_checks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


if __name__ == "__main__":
    print(json.dumps(run_checks(), indent=2, ensure_ascii=False))
