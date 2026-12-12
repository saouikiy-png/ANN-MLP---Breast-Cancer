"""Phase 4 — Partie B : Comparaison contrôlée des 5 fonctions d'activation dans un MLP."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.activations import get_activation
from src.config import EXPERIMENT_SEEDS, FIGURE_DPI, FIGURES_DIR, RESULTS_DIR
from src.data import prepare_data
from src.metrics import compute_binary_metrics
from src.mlp import MLP

ACTIVATIONS_SPEC: List[Tuple[str, str, Optional[float]]] = [
    ("Sigmoid", "sigmoid", None),
    ("Tanh", "tanh", None),
    ("ReLU", "relu", None),
    ("Leaky ReLU (α=0,01)", "leaky_relu", 0.01),
    ("ELU (α=1,0)", "elu", 1.0),
]


def _measure_diagnostics(model: MLP, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, float]:
    """Mesure la saturation (|z|>3), les neurones inactifs/morts et la norme du gradient sur W1."""
    X_col = X_train.T
    y_col = y_train.reshape(1, -1).astype(np.float64)
    _, cache = model.forward_with_cache(X_col, training=False)
    a_list = cache["a_list"]  # [X, a1, a2, logits]
    z_list = cache["z_list"]  # [z1, z2, z3]
    grad_w, _ = model.backward(cache, y_col)

    # Couches cachées uniquement (indices 0 et 1)
    hidden_z = np.concatenate([z_list[0].ravel(), z_list[1].ravel()])
    sat_frac = float(np.mean(np.abs(hidden_z) > 3.0))

    # Neurones dont la sortie post-activation est <= 0 sur TOUT le train
    dead_count = 0
    total_hidden = 0
    for a_h in (a_list[1], a_list[2]):
        total_hidden += a_h.shape[0]
        dead_count += int(np.sum(np.all(a_h <= 0.0, axis=1)))
    dead_frac = float(dead_count / total_hidden)

    return {
        "sat_frac": sat_frac,
        "dead_frac": dead_frac,
        "grad_norm_w1": float(np.linalg.norm(grad_w[0])),
        "grad_norm_w2": float(np.linalg.norm(grad_w[1])),
    }


def _run_activation_suite(
    data,
    init_strategy: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, List[float]]]]:
    """Exécute la suite des 5 activations sur 5 seeds pour une stratégie d'initialisation donnée.

    init_strategy:
    - 'fixed_he' : He normale pour toutes les activations (comparaison principale contrôlée)
    - 'matched'  : Xavier pour Sigmoid/Tanh, He pour ReLU/Leaky ReLU/ELU (comparaison complémentaire)
    """
    raw_rows: List[Dict[str, object]] = []
    histories_by_act: Dict[str, Dict[str, List[float]]] = {}

    for label, act_name, alpha in ACTIVATIONS_SPEC:
        if init_strategy == "fixed_he":
            init_m = "he"
        elif init_strategy == "matched":
            init_m = "xavier" if act_name in ("sigmoid", "tanh") else "he"
        else:
            raise ValueError(init_strategy)

        histories_by_act[label] = {}
        for seed in EXPERIMENT_SEEDS:
            model = MLP(
                n_features=data.X_train.shape[1],
                hidden_layers=(32, 16),
                activation=act_name,
                activation_alpha=alpha,
                init_method=init_m,
                optimizer="adam",
                lr=0.001,
                batch_size=32,
                epochs=300,
                early_stopping=True,
                patience=20,
                min_delta=1e-4,
                seed=seed,
            )
            diag_init = _measure_diagnostics(model, data.X_train, data.y_train)

            t0 = time.perf_counter()
            hist = model.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            duration = time.perf_counter() - t0
            epochs_run = len(hist["train_loss"])
            best_ep = model.best_epoch if model.best_epoch is not None else epochs_run
            best_val_loss = hist["val_loss"][best_ep - 1]

            diag_end = _measure_diagnostics(model, data.X_train, data.y_train)
            val_proba = model.predict_proba(data.X_val)
            m = compute_binary_metrics(data.y_val, val_proba)

            histories_by_act[label][str(seed)] = hist["val_loss"]

            raw_rows.append(
                {
                    "strategy": init_strategy,
                    "activation": label,
                    "act_key": act_name,
                    "init_method": init_m,
                    "seed": seed,
                    "val_loss": best_val_loss,
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "auc": m["auc"],
                    "epochs_run": epochs_run,
                    "best_epoch": best_ep,
                    "total_duration_s": duration,
                    "duration_per_epoch_ms": 1000.0 * duration / max(epochs_run, 1),
                    "dead_frac_end": diag_end["dead_frac"],
                    "sat_frac_end": diag_end["sat_frac"],
                    "grad_norm_w1_init": diag_init["grad_norm_w1"],
                    "grad_norm_w1_end": diag_end["grad_norm_w1"],
                }
            )

    df_raw = pd.DataFrame(raw_rows)

    # Différences appariées par seed par rapport à ReLU
    relu_losses = df_raw[df_raw["activation"] == "ReLU"].set_index("seed")["val_loss"]

    summary_rows: List[Dict[str, object]] = []
    metric_cols = [
        "val_loss",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
        "epochs_run",
        "best_epoch",
        "total_duration_s",
        "duration_per_epoch_ms",
        "dead_frac_end",
        "sat_frac_end",
        "grad_norm_w1_init",
        "grad_norm_w1_end",
    ]
    for label, _, _ in ACTIVATIONS_SPEC:
        sub = df_raw[df_raw["activation"] == label].set_index("seed")
        row: Dict[str, object] = {
            "Activation": label,
            "Init": sub["init_method"].iloc[0],
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std(ddof=1))

        paired_diff = sub["val_loss"] - relu_losses
        row["diff_vs_relu_val_loss_mean"] = float(paired_diff.mean())
        row["diff_vs_relu_val_loss_std"] = float(paired_diff.std(ddof=1))
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    return df_raw, df_summary, histories_by_act


def plot_activations_and_derivatives() -> None:
    """Figure 4.1 : Les 5 fonctions d'activation et leurs dérivées sur [-5, 5]."""
    z = np.linspace(-5.0, 5.0, 500)
    colors = ["#264653", "#2a9d8f", "#e76f51", "#e9c46a", "#8338ec"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for (label, act_name, alpha), col in zip(ACTIVATIONS_SPEC, colors):
        fn, dfn = get_activation(act_name, alpha=alpha)
        axes[0].plot(z, fn(z), label=label, color=col, linewidth=2.1)
        axes[1].plot(z, dfn(z), label=label, color=col, linewidth=2.1)

    axes[0].axhline(0, color="gray", linewidth=0.7, linestyle="--")
    axes[0].axvline(0, color="gray", linewidth=0.7, linestyle="--")
    axes[0].set_title("Fonctions d'activation f(z)")
    axes[0].set_xlabel("Pré-activation z")
    axes[0].set_ylabel("Sortie f(z)")
    axes[0].set_ylim(-1.5, 5.2)
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].axhline(0, color="gray", linewidth=0.7, linestyle="--")
    axes[1].axvline(0, color="gray", linewidth=0.7, linestyle="--")
    axes[1].set_title("Dérivées f'(z)")
    axes[1].set_xlabel("Pré-activation z")
    axes[1].set_ylabel("Dérivée f'(z)")
    axes[1].set_ylim(-0.15, 1.2)
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("Comparaison des 5 fonctions d'activation et de leurs dérivées", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_1_activations_and_derivatives.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_val_loss_curves(histories_by_act: Dict[str, Dict[str, List[float]]]) -> None:
    """Figure 4.2 : Courbes de val_loss (moyenne ± écart-type) pour la comparaison principale (He)."""
    colors = ["#264653", "#2a9d8f", "#e76f51", "#e9c46a", "#8338ec"]
    fig, ax = plt.subplots(figsize=(10, 5.6))

    for (label, _, _), col in zip(ACTIVATIONS_SPEC, colors):
        seqs = list(histories_by_act[label].values())
        max_len = max(len(s) for s in seqs)
        padded = np.full((len(seqs), max_len), np.nan)
        for i, s in enumerate(seqs):
            padded[i, : len(s)] = s
        mean_curve = np.nanmean(padded, axis=0)
        std_curve = np.nanstd(padded, axis=0)
        ep = np.arange(1, max_len + 1)
        ax.plot(ep, mean_curve, label=label, color=col, linewidth=2.1)
        ax.fill_between(ep, mean_curve - std_curve, mean_curve + std_curve, color=col, alpha=0.14)

    ax.set_title("Partie B (Init He fixe) — Validation Loss moyenne ± écart-type (5 seeds)")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Validation Loss (BCE)")
    ax.set_ylim(0.0, 0.75)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_2_part_b_val_loss_curves.png", dpi=FIGURE_DPI)
    plt.close(fig)


def plot_summary_bars(df_raw: pd.DataFrame) -> None:
    """Figure 4.3 : Boxplot + points des 5 seeds pour val_loss et F1 (comparaison principale He)."""
    order = [spec[0] for spec in ACTIVATIONS_SPEC]
    short_labels = ["Sigmoid", "Tanh", "ReLU", "Leaky ReLU", "ELU"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for ax, col, title, ylabel in [
        (axes[0], "val_loss", "Validation Loss (plus bas = meilleur)", "Validation Loss (BCE)"),
        (axes[1], "f1", "F1-score sur Validation (plus haut = meilleur)", "F1-score"),
    ]:
        data_groups = [df_raw.loc[df_raw["activation"] == act, col].values for act in order]
        ax.boxplot(data_groups, tick_labels=short_labels, showfliers=False)
        rng_plot = np.random.default_rng(0)
        for idx, vals in enumerate(data_groups, start=1):
            jitter = rng_plot.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(np.full_like(vals, idx, dtype=float) + jitter, vals, color="#1d3557", zorder=3, s=36)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Partie B (Init He fixe, 5 seeds) — Distribution des performances sur Validation",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_3_part_b_val_loss_f1_summary.png", dpi=FIGURE_DPI)
    plt.close(fig)


def run_part_b() -> Dict[str, object]:
    """Exécute la Partie B complète (comparaison principale He + complémentaire adaptée)."""
    data = prepare_data()

    plot_activations_and_derivatives()

    df_raw_he, df_sum_he, hist_he = _run_activation_suite(data, init_strategy="fixed_he")
    df_raw_match, df_sum_match, _ = _run_activation_suite(data, init_strategy="matched")

    df_raw_he.to_csv(RESULTS_DIR / "part_b_raw_fixed_he.csv", index=False, encoding="utf-8-sig")
    df_sum_he.to_csv(RESULTS_DIR / "part_b_tableau_a_fixed_he_val.csv", index=False, encoding="utf-8-sig")
    df_raw_match.to_csv(RESULTS_DIR / "part_b_raw_matched_init.csv", index=False, encoding="utf-8-sig")
    df_sum_match.to_csv(RESULTS_DIR / "part_b_tableau_a_matched_init_val.csv", index=False, encoding="utf-8-sig")

    plot_val_loss_curves(hist_he)
    plot_summary_bars(df_raw_he)

    with open(RESULTS_DIR / "part_b_histories_he.json", "w", encoding="utf-8") as f:
        json.dump(hist_he, f, indent=2, ensure_ascii=False)

    return {
        "fixed_he_summary": df_sum_he[
            [
                "Activation",
                "Init",
                "val_loss_mean",
                "val_loss_std",
                "accuracy_mean",
                "f1_mean",
                "auc_mean",
                "epochs_run_mean",
                "duration_per_epoch_ms_mean",
                "diff_vs_relu_val_loss_mean",
                "diff_vs_relu_val_loss_std",
                "dead_frac_end_mean",
                "sat_frac_end_mean",
            ]
        ].to_dict(orient="records"),
        "matched_init_summary": df_sum_match[
            [
                "Activation",
                "Init",
                "val_loss_mean",
                "val_loss_std",
                "accuracy_mean",
                "f1_mean",
                "auc_mean",
                "epochs_run_mean",
            ]
        ].to_dict(orient="records"),
    }


if __name__ == "__main__":
    print(json.dumps(run_part_b(), indent=2, ensure_ascii=False))
