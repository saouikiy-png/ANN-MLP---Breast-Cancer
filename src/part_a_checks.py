"""Vérifications complémentaires demandées pour la Partie A (sans refaire la phase)."""

from __future__ import annotations

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.ann import SingleLayerANN
from src.config import FIGURE_DPI, FIGURES_DIR, RESULTS_DIR
from src.data import prepare_data
from src.losses import bce_with_logits, regularization_loss
from src.metrics import compute_binary_metrics


def run_part_a_checks() -> dict:
    data = prepare_data()
    n_features = data.X_train.shape[1]

    # 1. Vérification que les seeds changent bien les poids initiaux
    m0 = SingleLayerANN(n_features=n_features, init_method="xavier", seed=0)
    m42 = SingleLayerANN(n_features=n_features, init_method="xavier", seed=42)
    init_l2_diff = float(np.linalg.norm(m0.W - m42.W))

    # 2. Courbes mini-batch (bs=32) vs full-batch à lr=0.5
    ann_fb = SingleLayerANN(n_features=n_features, lr=0.5, epochs=300, batch_size=None, seed=42)
    h_fb = ann_fb.fit(data.X_train, data.y_train, data.X_val, data.y_val)

    ann_mb = SingleLayerANN(n_features=n_features, lr=0.5, epochs=300, batch_size=32, seed=42)
    h_mb = ann_mb.fit(data.X_train, data.y_train, data.X_val, data.y_val)

    ep = np.arange(1, 301)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    axes[0].plot(ep, h_fb["train_loss"], label="Train Loss", color="#1d3557", linewidth=2)
    axes[0].plot(ep, h_fb["val_loss"], label="Validation Loss", color="#e63946", linewidth=2)
    axes[0].set_title("Full-batch (N=398), lr=0.5")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Binary Cross-Entropy (BCE)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(ep, h_mb["train_loss"], label="Train Loss", color="#1d3557", linewidth=1.6)
    axes[1].plot(ep, h_mb["val_loss"], label="Validation Loss", color="#e63946", linewidth=1.6)
    axes[1].set_title("Mini-batch (B=32), lr=0.5")
    axes[1].set_xlabel("Époque")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("ANN 1 couche (lr=0.5) : Full-batch vs Mini-batch", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_3_ann_minibatch_vs_fullbatch.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # 3. LogisticRegression convergence check + régularisation L2 équivalente l2 = 1/(C*N)
    warnings_list = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lr_unreg = LogisticRegression(C=1e6, max_iter=10000, random_state=42)
        lr_unreg.fit(data.X_train, data.y_train)
        warnings_list = [str(item.message) for item in w]

    p_unreg = lr_unreg.predict_proba(data.X_val)[:, 1]
    loss_unreg = float(log_loss(data.y_val, p_unreg))
    m_unreg = compute_binary_metrics(data.y_val, p_unreg)

    # Équivalence L2 à l'optimum : l2_ANN = 1 / (C * N_train) pour C=1.0 -> 1 / 398 ≈ 0.0025126
    n_train = data.X_train.shape[0]
    l2_eq = 1.0 / float(n_train)
    # Entraînement d'un ANN 1 couche avec L2 = 1/398 (600 epochs full-batch lr=0.5 pour converger près de l'optimum)
    ann_l2 = SingleLayerANN(n_features=n_features, lr=0.5, epochs=600, batch_size=None, seed=42)
    X_tr_col = data.X_train.T
    y_tr_col = data.y_train.reshape(1, -1).astype(np.float64)
    for _ in range(600):
        z_b = ann_l2._logits(X_tr_col)
        from src.losses import bce_with_logits_grad

        dz = bce_with_logits_grad(z_b, y_tr_col)
        grad_W = dz @ X_tr_col.T + l2_eq * ann_l2.W
        grad_b = np.sum(dz, axis=1, keepdims=True)
        ann_l2.W -= ann_l2.lr * grad_W
        ann_l2.b -= ann_l2.lr * grad_b

    p_ann_l2 = ann_l2.predict_proba(data.X_val)
    loss_ann_l2 = ann_l2.compute_cost(data.X_val, data.y_val)
    m_ann_l2 = compute_binary_metrics(data.y_val, p_ann_l2)

    lr_c1 = LogisticRegression(C=1.0, max_iter=10000, random_state=42)
    lr_c1.fit(data.X_train, data.y_train)
    p_c1 = lr_c1.predict_proba(data.X_val)[:, 1]
    loss_c1 = float(log_loss(data.y_val, p_c1))
    m_c1 = compute_binary_metrics(data.y_val, p_c1)

    out = {
        "init_W_l2_diff_seed0_vs_seed42": init_l2_diff,
        "minibatch_bs32_lr05_final_train_loss": float(h_mb["train_loss"][-1]),
        "minibatch_bs32_lr05_final_val_loss": float(h_mb["val_loss"][-1]),
        "minibatch_bs32_lr05_min_val_loss": float(min(h_mb["val_loss"])),
        "logreg_C1e6_max_iter10000_n_iter": int(lr_unreg.n_iter_[0]),
        "logreg_C1e6_warnings": warnings_list,
        "logreg_C1e6_val_loss": loss_unreg,
        "logreg_C1e6_val_acc": m_unreg["accuracy"],
        "l2_equiv_value": l2_eq,
        "ann_l2_equiv_val_loss": loss_ann_l2,
        "ann_l2_equiv_val_acc": m_ann_l2["accuracy"],
        "logreg_C1_val_loss": loss_c1,
        "logreg_C1_val_acc": m_c1["accuracy"],
        "max_abs_weight_diff_ann_l2_vs_logreg_C1": float(
            np.max(np.abs(ann_l2.W.ravel() - lr_c1.coef_.ravel()))
        ),
    }
    with open(RESULTS_DIR / "part_a_checks.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


if __name__ == "__main__":
    print(json.dumps(run_part_a_checks(), indent=2, ensure_ascii=False))
