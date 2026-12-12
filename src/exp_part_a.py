"""Phase 3 — Partie A : ANN à une seule couche (30 entrées -> 1 sortie sigmoïde, 31 paramètres)."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.ann import SingleLayerANN
from src.config import EXPERIMENT_SEEDS, FIGURE_DPI, FIGURES_DIR, RESULTS_DIR
from src.data import prepare_data
from src.metrics import compute_binary_metrics, compute_convergence_epoch


def run_part_a() -> Dict[str, object]:
    """Exécute la grille de validation, l'analyse 5 seeds, les figures et le contrôle LogisticRegression."""
    data = prepare_data()
    n_features = data.X_train.shape[1]

    # 1. Tableau d'architecture
    arch_df = pd.DataFrame(
        [
            {
                "Couche": "Entrée -> Sortie (Sigmoïde)",
                "Forme de W": f"(1, {n_features})",
                "Forme de b": "(1, 1)",
                "Nb de paramètres": n_features + 1,
                "Activation": "Sigmoïde (logits -> probabilité)",
            }
        ]
    )
    arch_df.to_csv(RESULTS_DIR / "part_a_architecture.csv", index=False, encoding="utf-8-sig")

    # 2. Grille contrôlée sur VALIDATION uniquement (un paramètre à la fois)
    epochs = 300
    grid_rows: List[Dict[str, object]] = []

    # Étape 2a : variation du learning rate en full-batch (comme le code de cours)
    for lr in [0.001, 0.01, 0.1, 0.5]:
        t0 = time.perf_counter()
        model = SingleLayerANN(
            n_features=n_features,
            lr=lr,
            epochs=epochs,
            batch_size=None,
            init_method="xavier",
            seed=42,
        )
        hist = model.fit(data.X_train, data.y_train, data.X_val, data.y_val)
        duration = time.perf_counter() - t0
        val_proba = model.predict_proba(data.X_val)
        m = compute_binary_metrics(data.y_val, val_proba)
        conv_ep = compute_convergence_epoch(hist["val_loss"])
        grid_rows.append(
            {
                "etape": "1_lr_full_batch",
                "batch_mode": "full_batch (398)",
                "batch_size": 398,
                "lr": lr,
                "epochs": epochs,
                "conv_epoch": conv_ep,
                "train_loss": round(hist["train_loss"][-1], 6),
                "val_loss": round(hist["val_loss"][-1], 6),
                "val_acc": round(m["accuracy"], 4),
                "val_precision": round(m["precision"], 4),
                "val_recall": round(m["recall"], 4),
                "val_f1": round(m["f1"], 4),
                "val_auc": round(m["auc"], 4),
                "duration_s": round(duration, 4),
            }
        )

    # Meilleur lr de l'étape 1 selon val_loss minimale
    df_step1 = pd.DataFrame(grid_rows)
    best_lr_row = df_step1.sort_values(["val_loss", "val_f1"], ascending=[True, False]).iloc[0]
    best_lr = float(best_lr_row["lr"])

    # Étape 2b : comparaison full-batch vs mini-batch (batch_size=32) à lr fixé
    for bs_label, bs_val in [("mini_batch (32)", 32), ("mini_batch (64)", 64)]:
        t0 = time.perf_counter()
        model = SingleLayerANN(
            n_features=n_features,
            lr=best_lr,
            epochs=epochs,
            batch_size=bs_val,
            init_method="xavier",
            seed=42,
        )
        hist = model.fit(data.X_train, data.y_train, data.X_val, data.y_val)
        duration = time.perf_counter() - t0
        val_proba = model.predict_proba(data.X_val)
        m = compute_binary_metrics(data.y_val, val_proba)
        conv_ep = compute_convergence_epoch(hist["val_loss"])
        grid_rows.append(
            {
                "etape": "2_batch_size",
                "batch_mode": bs_label,
                "batch_size": bs_val,
                "lr": best_lr,
                "epochs": epochs,
                "conv_epoch": conv_ep,
                "train_loss": round(hist["train_loss"][-1], 6),
                "val_loss": round(hist["val_loss"][-1], 6),
                "val_acc": round(m["accuracy"], 4),
                "val_precision": round(m["precision"], 4),
                "val_recall": round(m["recall"], 4),
                "val_f1": round(m["f1"], 4),
                "val_auc": round(m["auc"], 4),
                "duration_s": round(duration, 4),
            }
        )

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(RESULTS_DIR / "part_a_grid_val.csv", index=False, encoding="utf-8-sig")

    # Sélection du meilleur mode sur VALIDATION uniquement
    best_row = grid_df.sort_values(["val_loss", "val_f1"], ascending=[True, False]).iloc[0]
    chosen_lr = float(best_row["lr"])
    chosen_bs: Optional[int] = (
        None if str(best_row["batch_mode"]).startswith("full_batch") else int(best_row["batch_size"])
    )

    # 3. Entraînement sur les 5 seeds pour la configuration retenue
    seed_rows: List[Dict[str, object]] = []
    histories: Dict[str, Dict[str, List[float]]] = {}
    weights_by_seed: List[np.ndarray] = []
    ref_model: Optional[SingleLayerANN] = None

    for seed in EXPERIMENT_SEEDS:
        t0 = time.perf_counter()
        model = SingleLayerANN(
            n_features=n_features,
            lr=chosen_lr,
            epochs=epochs,
            batch_size=chosen_bs,
            init_method="xavier",
            seed=seed,
        )
        hist = model.fit(data.X_train, data.y_train, data.X_val, data.y_val)
        duration = time.perf_counter() - t0
        histories[str(seed)] = hist
        weights_by_seed.append(model.W.ravel().copy())

        if seed == 42:
            ref_model = model

        val_proba = model.predict_proba(data.X_val)
        m = compute_binary_metrics(data.y_val, val_proba)
        conv_ep = compute_convergence_epoch(hist["val_loss"])
        seed_rows.append(
            {
                "seed": seed,
                "train_loss": hist["train_loss"][-1],
                "val_loss": hist["val_loss"][-1],
                "val_acc": m["accuracy"],
                "val_precision": m["precision"],
                "val_recall": m["recall"],
                "val_f1": m["f1"],
                "val_auc": m["auc"],
                "conv_epoch": conv_ep,
                "duration_s": duration,
            }
        )

    seeds_df = pd.DataFrame(seed_rows)
    seeds_df.to_csv(RESULTS_DIR / "part_a_5seeds_val.csv", index=False, encoding="utf-8-sig")

    summary_cols = [
        "train_loss",
        "val_loss",
        "val_acc",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_auc",
        "conv_epoch",
        "duration_s",
    ]
    summary_stats = {
        col: {
            "mean": float(seeds_df[col].mean()),
            "std": float(seeds_df[col].std(ddof=1)),
        }
        for col in summary_cols
    }

    with open(RESULTS_DIR / "part_a_histories.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chosen_config": {
                    "activation": "sigmoid",
                    "loss": "BCEWithLogits (logaddexp)",
                    "optimizer": "GD" if chosen_bs is None else "Mini-batch SGD",
                    "lr": chosen_lr,
                    "batch_size": "full_batch (398)" if chosen_bs is None else chosen_bs,
                    "epochs": epochs,
                    "init_method": "xavier",
                    "seeds": EXPERIMENT_SEEDS,
                },
                "summary_val_5seeds": summary_stats,
                "histories": histories,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # 4a. Figure : Courbes Training Loss vs Validation Loss (5 seeds + moyenne)
    ep_axis = np.arange(1, epochs + 1)
    tr_mat = np.array([histories[str(s)]["train_loss"] for s in EXPERIMENT_SEEDS])
    va_mat = np.array([histories[str(s)]["val_loss"] for s in EXPERIMENT_SEEDS])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, s in enumerate(EXPERIMENT_SEEDS):
        ax.plot(ep_axis, tr_mat[i], color="#1d3557", alpha=0.22, linewidth=1.0)
        ax.plot(ep_axis, va_mat[i], color="#e63946", alpha=0.22, linewidth=1.0)

    ax.plot(ep_axis, tr_mat.mean(axis=0), color="#1d3557", linewidth=2.3, label="Train Loss (moyenne 5 seeds)")
    ax.plot(ep_axis, va_mat.mean(axis=0), color="#e63946", linewidth=2.3, label="Validation Loss (moyenne 5 seeds)")
    ax.set_title(
        f"ANN à une couche — Évolution de la perte BCE (lr={chosen_lr}, "
        f"{'full-batch' if chosen_bs is None else f'batch={chosen_bs}'})"
    )
    ax.set_xlabel("Époque")
    ax.set_ylabel("Binary Cross-Entropy (BCE)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_1_ann_loss_curves.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # 4b. Figure : Top 10 poids appris (variables standardisées, moyenne sur 5 seeds)
    mean_w = np.mean(np.vstack(weights_by_seed), axis=0)
    w_df = pd.DataFrame({"feature": data.feature_names, "weight": mean_w, "abs_weight": np.abs(mean_w)})
    w_df = w_df.sort_values("abs_weight", ascending=False).reset_index(drop=True)
    w_df.to_csv(RESULTS_DIR / "part_a_weights_mean.csv", index=False, encoding="utf-8-sig")

    top10 = w_df.head(10).iloc[::-1]
    colors = ["#e63946" if v > 0 else "#2a9d8f" for v in top10["weight"]]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(top10["feature"], top10["weight"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_title("ANN à une couche — 10 variables les plus influentes (poids standardisés moyens)")
    ax.set_xlabel("Poids appris w_j (> 0 : oriente vers Malin ; < 0 : oriente vers Bénin)")
    ax.set_ylabel("Variable (standardisée)")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_2_ann_top_weights.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # 5. Exemples de prédictions sur VALIDATION (seed 42)
    assert ref_model is not None
    val_proba_ref = ref_model.predict_proba(data.X_val)
    val_pred_ref = ref_model.predict(data.X_val)
    pred_df = pd.DataFrame(
        {
            "index_val": np.arange(len(data.y_val)),
            "y_reel": data.y_val,
            "classe_reelle": np.where(data.y_val == 1, "Malin", "Bénin"),
            "proba_malin": np.round(val_proba_ref, 4),
            "classe_predite": val_pred_ref,
            "erreur_abs": np.round(np.abs(data.y_val - val_proba_ref), 4),
            "correct": (data.y_val == val_pred_ref),
        }
    )
    misclassified = pred_df[~pred_df["correct"]]
    correct_sample = pred_df[pred_df["correct"]].head(6)
    examples_df = pd.concat([misclassified, correct_sample], ignore_index=True)
    examples_df.to_csv(RESULTS_DIR / "part_a_val_predictions_examples.csv", index=False, encoding="utf-8-sig")

    # 6. Contrôle de cohérence : LogisticRegression sklearn sur VALIDATION
    lr_sk_unreg = LogisticRegression(C=1e6, max_iter=2000, random_state=42)
    lr_sk_unreg.fit(data.X_train, data.y_train)
    sk_proba_unreg = lr_sk_unreg.predict_proba(data.X_val)[:, 1]
    sk_metrics_unreg = compute_binary_metrics(data.y_val, sk_proba_unreg)
    sk_loss_unreg = float(log_loss(data.y_val, sk_proba_unreg))

    lr_sk_l2 = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    lr_sk_l2.fit(data.X_train, data.y_train)
    sk_proba_l2 = lr_sk_l2.predict_proba(data.X_val)[:, 1]
    sk_metrics_l2 = compute_binary_metrics(data.y_val, sk_proba_l2)
    sk_loss_l2 = float(log_loss(data.y_val, sk_proba_l2))

    ann_ref_metrics = compute_binary_metrics(data.y_val, val_proba_ref)
    ann_ref_loss = ref_model.compute_cost(data.X_val, data.y_val)

    cmp_df = pd.DataFrame(
        [
            {
                "Modèle": "ANN 1 couche NumPy (seed=42)",
                "Optimiseur": "GD full-batch (lr=0.5, 300 ep.)",
                "val_loss": round(ann_ref_loss, 6),
                "Accuracy": round(ann_ref_metrics["accuracy"], 4),
                "Precision": round(ann_ref_metrics["precision"], 4),
                "Recall": round(ann_ref_metrics["recall"], 4),
                "F1": round(ann_ref_metrics["f1"], 4),
                "AUC": round(ann_ref_metrics["auc"], 4),
            },
            {
                "Modèle": "sklearn LogisticRegression (C=1.0, L2)",
                "Optimiseur": "L-BFGS (quasi-Newton)",
                "val_loss": round(sk_loss_l2, 6),
                "Accuracy": round(sk_metrics_l2["accuracy"], 4),
                "Precision": round(sk_metrics_l2["precision"], 4),
                "Recall": round(sk_metrics_l2["recall"], 4),
                "F1": round(sk_metrics_l2["f1"], 4),
                "AUC": round(sk_metrics_l2["auc"], 4),
            },
            {
                "Modèle": "sklearn LogisticRegression (C=1e6, quasi sans L2)",
                "Optimiseur": "L-BFGS (quasi-Newton)",
                "val_loss": round(sk_loss_unreg, 6),
                "Accuracy": round(sk_metrics_unreg["accuracy"], 4),
                "Precision": round(sk_metrics_unreg["precision"], 4),
                "Recall": round(sk_metrics_unreg["recall"], 4),
                "F1": round(sk_metrics_unreg["f1"], 4),
                "AUC": round(sk_metrics_unreg["auc"], 4),
            },
        ]
    )
    cmp_df.to_csv(RESULTS_DIR / "part_a_logreg_comparison_val.csv", index=False, encoding="utf-8-sig")

    return {
        "chosen_lr": chosen_lr,
        "chosen_batch_size": chosen_bs,
        "summary_val_5seeds": summary_stats,
        "n_misclassified_val_seed42": int(len(misclassified)),
        "logreg_comparison_val": cmp_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    res = run_part_a()
    print(json.dumps(res, indent=2, ensure_ascii=False))
