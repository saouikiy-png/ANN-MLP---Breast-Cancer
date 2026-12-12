"""Phase 6 — Partie D : MLP, architectures, non-linéarité, XOR, make_moons, PCA 2D et diagnostic d'init."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.activations import tanh
from src.config import EXPERIMENT_SEEDS, FIGURE_DPI, FIGURES_DIR, RESULTS_DIR
from src.data import prepare_data
from src.metrics import compute_binary_metrics
from src.mlp import MLP, count_mlp_parameters


def _run_d1_architectures(data) -> Tuple[pd.DataFrame, Tuple[int, ...], MLP]:
    """D1 : Tableau C — Comparaison de 0, 1, 2 et 3 couches cachées sur Validation (5 seeds)."""
    archs: List[Tuple[str, Tuple[int, ...]]] = [
        ("0 couche () [ANN Adam]", ()),
        ("1 couche (8)", (8,)),
        ("1 couche (32)", (32,)),
        ("2 couches (32, 16)", (32, 16)),
        ("2 couches (64, 32)", (64, 32)),
        ("3 couches (32, 16, 8)", (32, 16, 8)),
        ("3 couches (64, 32, 16)", (64, 32, 16)),
    ]

    raw_rows: List[Dict[str, object]] = []
    models_seed42: Dict[Tuple[int, ...], MLP] = {}
    n_features = data.X_train.shape[1]

    for label, hidden in archs:
        n_params = count_mlp_parameters((n_features, *hidden, 1))
        for seed in EXPERIMENT_SEEDS:
            m = MLP(
                n_features=n_features,
                hidden_layers=hidden,
                activation="relu",
                init_method="he",
                optimizer="adam",
                lr=0.001,
                batch_size=32,
                epochs=300,
                early_stopping=True,
                patience=20,
                min_delta=1e-4,
                seed=seed,
            )
            t0 = time.perf_counter()
            hist = m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            dur = time.perf_counter() - t0
            best_ep = m.best_epoch if m.best_epoch is not None else len(hist["val_loss"])
            val_loss = hist["val_loss"][best_ep - 1]
            met = compute_binary_metrics(data.y_val, m.predict_proba(data.X_val))

            if seed == 42:
                models_seed42[hidden] = m

            raw_rows.append(
                {
                    "architecture": label,
                    "hidden_layers": str(hidden),
                    "n_params": n_params,
                    "seed": seed,
                    "val_loss": val_loss,
                    "accuracy": met["accuracy"],
                    "f1": met["f1"],
                    "auc": met["auc"],
                    "epochs_run": len(hist["val_loss"]),
                    "duration_s": dur,
                }
            )

    df_raw = pd.DataFrame(raw_rows)
    base_losses = df_raw[df_raw["hidden_layers"] == "()"].set_index("seed")["val_loss"]

    sum_rows = []
    for label, hidden in archs:
        sub = df_raw[df_raw["hidden_layers"] == str(hidden)].set_index("seed")
        diff = sub["val_loss"] - base_losses
        sum_rows.append(
            {
                "Architecture": label,
                "hidden_layers": str(hidden),
                "Nb paramètres": int(sub["n_params"].iloc[0]),
                "val_loss_mean": float(sub["val_loss"].mean()),
                "val_loss_std": float(sub["val_loss"].std(ddof=1)),
                "accuracy_mean": float(sub["accuracy"].mean()),
                "f1_mean": float(sub["f1"].mean()),
                "auc_mean": float(sub["auc"].mean()),
                "diff_vs_ann0_mean": float(diff.mean()),
                "diff_vs_ann0_std": float(diff.std(ddof=1)),
            }
        )

    df_sum = pd.DataFrame(sum_rows)

    # Règle de sélection déclarée à l'avance (parmi les MLP >= 1 couche cachée, et comparaison avec 0 couche)
    mlp_only = df_sum[df_sum["hidden_layers"] != "()"].copy()
    best_idx = mlp_only["val_loss_mean"].idxmin()
    best_row = mlp_only.loc[best_idx]
    best_val = float(best_row["val_loss_mean"])
    best_std = float(best_row["val_loss_std"])

    # Si une architecture MLP plus simple (moins de paramètres) est à moins d'un écart-type, on la retient
    candidates = mlp_only[mlp_only["val_loss_mean"] <= best_val + best_std].sort_values("Nb paramètres")
    chosen_hidden_str = str(candidates.iloc[0]["hidden_layers"])
    chosen_hidden = tuple(eval(chosen_hidden_str))  # sûr : tuples d'entiers contrôlés

    df_sum.to_csv(RESULTS_DIR / "part_d1_tableau_c_architectures_val.csv", index=False, encoding="utf-8-sig")
    return df_sum, chosen_hidden, models_seed42[chosen_hidden]


def _run_d2_nonlinearity(data) -> Dict[str, object]:
    """D2 : Preuve mathématique + numérique W_eff = W2@W1, b_eff = W2@b1+b2, et linéaire vs non linéaire."""
    lin_mlp = MLP(
        n_features=data.X_train.shape[1],
        hidden_layers=(16,),
        activation="linear",
        init_method="xavier",
        optimizer="adam",
        lr=0.001,
        batch_size=32,
        epochs=100,
        seed=42,
    )
    lin_mlp.fit(data.X_train, data.y_train, data.X_val, data.y_val)

    W1, W2 = lin_mlp.weights[0], lin_mlp.weights[1]
    b1, b2 = lin_mlp.biases[0], lin_mlp.biases[1]
    W_eff = W2 @ W1
    b_eff = W2 @ b1 + b2

    logits_mlp, _ = lin_mlp.forward_with_cache(data.X_val.T, training=False)
    logits_eff = W_eff @ data.X_val.T + b_eff
    max_abs_err = float(np.max(np.abs(logits_mlp - logits_eff)))

    # Comparaison linéaire vs ReLU vs Tanh sur (32, 16), 5 seeds
    cmp_rows = []
    for act_lbl, act_key, init_m in [
        ("Linéaire", "linear", "xavier"),
        ("ReLU", "relu", "he"),
        ("Tanh", "tanh", "xavier"),
    ]:
        vl_list, acc_list, f1_list, auc_list = [], [], [], []
        for seed in EXPERIMENT_SEEDS:
            m = MLP(
                n_features=data.X_train.shape[1],
                hidden_layers=(32, 16),
                activation=act_key,
                init_method=init_m,
                optimizer="adam",
                lr=0.001,
                batch_size=32,
                epochs=300,
                early_stopping=True,
                patience=20,
                seed=seed,
            )
            hist = m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            best_ep = m.best_epoch if m.best_epoch is not None else len(hist["val_loss"])
            vl_list.append(hist["val_loss"][best_ep - 1])
            met = compute_binary_metrics(data.y_val, m.predict_proba(data.X_val))
            acc_list.append(met["accuracy"])
            f1_list.append(met["f1"])
            auc_list.append(met["auc"])
        cmp_rows.append(
            {
                "Activation": act_lbl,
                "val_loss_mean": float(np.mean(vl_list)),
                "val_loss_std": float(np.std(vl_list, ddof=1)),
                "accuracy_mean": float(np.mean(acc_list)),
                "f1_mean": float(np.mean(f1_list)),
                "auc_mean": float(np.mean(auc_list)),
            }
        )
    pd.DataFrame(cmp_rows).to_csv(RESULTS_DIR / "part_d2_linear_vs_nonlinear_val.csv", index=False, encoding="utf-8-sig")

    # Figure 6.1 : Transformation affine vs activation non linéaire (calculée)
    x = np.linspace(-2.5, 2.5, 300)
    z_aff = 0.85 * x + 0.2
    y_tanh = tanh(z_aff)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(x, z_aff, label="Transformation affine : z = 0,85x + 0,2", color="#1d3557", linewidth=2.2)
    ax.plot(x, y_tanh, label="Activation non linéaire : tanh(0,85x + 0,2)", color="#e76f51", linewidth=2.2)
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_title("Effet d'une activation non linéaire sur une transformation affine")
    ax.set_xlabel("Entrée x")
    ax.set_ylabel("Sortie")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_1_affine_vs_nonlinear.png", dpi=FIGURE_DPI)
    plt.close(fig)

    return {
        "max_abs_diff_W2W1_equivalence": max_abs_err,
        "linear_vs_nonlinear": cmp_rows,
    }


def _run_d3_xor() -> Dict[str, object]:
    """D3 : XOR (4 points et version bruitée 200 points) — linéaire vs MLP tanh (2, 3, 4 neurones)."""
    X_xor4 = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor4 = np.array([0, 1, 1, 0], dtype=np.int64)

    # Modèle linéaire (0 couche cachée) sur XOR 4 points
    lin_xor = MLP(n_features=2, hidden_layers=(), optimizer="adam", lr=0.05, batch_size=4, epochs=400, seed=42)
    lin_xor.fit(X_xor4, y_xor4)
    lin_acc4 = lin_xor.accuracy(X_xor4, y_xor4)

    # MLP 1 couche cachée tanh avec 2, 3, 4 neurones sur 5 seeds
    xor_rows = []
    best_h2_model = None
    for h in [2, 3, 4]:
        accs = []
        for seed in EXPERIMENT_SEEDS:
            m = MLP(
                n_features=2,
                hidden_layers=(h,),
                activation="tanh",
                init_method="xavier",
                optimizer="adam",
                lr=0.05,
                batch_size=4,
                epochs=800,
                seed=seed,
            )
            m.fit(X_xor4, y_xor4)
            acc = m.accuracy(X_xor4, y_xor4)
            accs.append(acc)
            if h == 2 and acc == 1.0 and best_h2_model is None:
                best_h2_model = m
        xor_rows.append(
            {
                "hidden_neurons": h,
                "accs_by_seed": accs,
                "n_seeds_100pct": int(sum(a == 1.0 for a in accs)),
                "mean_acc": float(np.mean(accs)),
            }
        )

    # Version bruitée de 200 points
    rng = np.random.default_rng(42)
    idx_base = rng.integers(0, 4, size=200)
    X_xor_n = X_xor4[idx_base] + rng.normal(0.0, 0.18, size=(200, 2))
    y_xor_n = y_xor4[idx_base]
    X_xn_tr, X_xn_va, y_xn_tr, y_xn_va = train_test_split(
        X_xor_n, y_xor_n, test_size=0.30, stratify=y_xor_n, random_state=42
    )
    m_lin_n = MLP(n_features=2, hidden_layers=(), optimizer="adam", lr=0.05, batch_size=32, epochs=300, seed=42)
    m_lin_n.fit(X_xn_tr, y_xn_tr)
    m_mlp_n = MLP(n_features=2, hidden_layers=(4,), activation="tanh", init_method="xavier", optimizer="adam", lr=0.05, batch_size=32, epochs=400, seed=42)
    m_mlp_n.fit(X_xn_tr, y_xn_tr)

    # Figure 6.2 : 3 volets (frontière linéaire 4 pts, frontière MLP 4 pts, espace caché h=2)
    xx, yy = np.meshgrid(np.linspace(-0.4, 1.4, 200), np.linspace(-0.4, 1.4, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, mdl, title in [
        (axes[0], lin_xor, f"Modèle linéaire (0 couche)\nAccuracy XOR = {lin_acc4:.0%}"),
        (axes[1], best_h2_model, "MLP (1 couche, 2 neurones tanh)\nAccuracy XOR = 100 %"),
    ]:
        zz = mdl.predict_proba(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=[0, 0.5, 1], colors=["#2a9d8f", "#e63946"], alpha=0.25)
        ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.5)
        for cls, col, mk in [(0, "#2a9d8f", "o"), (1, "#e63946", "s")]:
            pts = X_xor4[y_xor4 == cls]
            ax.scatter(pts[:, 0], pts[:, 1], c=col, marker=mk, s=110, edgecolors="black", label=f"Classe {cls}")
        ax.set_title(title)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.25)

    # Espace caché pour best_h2_model
    _, cache_h = best_h2_model.forward_with_cache(X_xor4.T, training=False)
    H = cache_h["a_list"][1].T  # (4, 2)
    for cls, col, mk in [(0, "#2a9d8f", "o"), (1, "#e63946", "s")]:
        pts = H[y_xor4 == cls]
        axes[2].scatter(pts[:, 0], pts[:, 1], c=col, marker=mk, s=110, edgecolors="black", label=f"Classe {cls}")
    axes[2].set_title("Représentation cachée (h1, h2)\nSéparable linéairement")
    axes[2].set_xlabel("Neurone caché h1")
    axes[2].set_ylabel("Neurone caché h2")
    axes[2].legend()
    axes[2].grid(True, alpha=0.25)

    fig.suptitle("Partie D3 — Problème XOR : échec linéaire vs réussite du MLP", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_2_xor_decision_boundaries.png", dpi=FIGURE_DPI)
    plt.close(fig)

    out = {
        "xor4_linear_acc": lin_acc4,
        "xor4_mlp_results": xor_rows,
        "xor_noisy200_linear_val_acc": m_lin_n.accuracy(X_xn_va, y_xn_va),
        "xor_noisy200_mlp4_val_acc": m_mlp_n.accuracy(X_xn_va, y_xn_va),
    }
    with open(RESULTS_DIR / "part_d3_xor.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


def _run_d4_make_moons() -> Dict[str, object]:
    """D4 : Jeu synthétique 2D make_moons (bruit=0.25) — modèle linéaire vs MLP."""
    X_m, y_m = make_moons(n_samples=300, noise=0.25, random_state=42)
    X_tr, X_va, y_tr, y_va = train_test_split(X_m, y_m, test_size=0.30, stratify=y_m, random_state=42)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_va_s = sc.transform(X_va)

    m_lin = MLP(n_features=2, hidden_layers=(), optimizer="adam", lr=0.05, batch_size=32, epochs=200, seed=42)
    m_lin.fit(X_tr_s, y_tr, X_va_s, y_va)
    met_lin = compute_binary_metrics(y_va, m_lin.predict_proba(X_va_s))

    m_mlp = MLP(n_features=2, hidden_layers=(16, 16), activation="tanh", init_method="xavier", optimizer="adam", lr=0.01, batch_size=32, epochs=300, early_stopping=True, patience=20, seed=42)
    m_mlp.fit(X_tr_s, y_tr, X_va_s, y_va)
    met_mlp = compute_binary_metrics(y_va, m_mlp.predict_proba(X_va_s))

    xx, yy = np.meshgrid(
        np.linspace(X_tr_s[:, 0].min() - 0.6, X_tr_s[:, 0].max() + 0.6, 220),
        np.linspace(X_tr_s[:, 1].min() - 0.6, X_tr_s[:, 1].max() + 0.6, 220),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mdl, title in [
        (axes[0], m_lin, f"Linéaire (0 couche) — Val Acc={met_lin['accuracy']:.3f}, F1={met_lin['f1']:.3f}"),
        (axes[1], m_mlp, f"MLP (16, 16) Tanh — Val Acc={met_mlp['accuracy']:.3f}, F1={met_mlp['f1']:.3f}"),
    ]:
        zz = mdl.predict_proba(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.55)
        ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.5)
        ax.scatter(X_va_s[y_va == 0, 0], X_va_s[y_va == 0, 1], c="#2a9d8f", edgecolors="k", s=35, label="Classe 0")
        ax.scatter(X_va_s[y_va == 1, 0], X_va_s[y_va == 1, 1], c="#e63946", edgecolors="k", s=35, label="Classe 1")
        ax.set_title(title)
        ax.set_xlabel("x1 (standardisé)")
        ax.set_ylabel("x2 (standardisé)")
        ax.legend()
        ax.grid(True, alpha=0.2)

    fig.suptitle("Partie D4 — Jeu synthétique make_moons (bruit=0,25, hors dataset Breast Cancer)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_3_make_moons_boundaries.png", dpi=FIGURE_DPI)
    plt.close(fig)

    df_moons = pd.DataFrame(
        [
            {"Modèle": "Linéaire (0 couche)", "val_acc": met_lin["accuracy"], "val_f1": met_lin["f1"], "val_auc": met_lin["auc"]},
            {"Modèle": "MLP (16, 16) Tanh", "val_acc": met_mlp["accuracy"], "val_f1": met_mlp["f1"], "val_auc": met_mlp["auc"]},
        ]
    )
    df_moons.to_csv(RESULTS_DIR / "part_d4_moons_val.csv", index=False, encoding="utf-8-sig")
    return {"moons_val": df_moons.to_dict(orient="records")}


def _run_d5_pca_2d_and_30d(data, chosen_model_30d: MLP, chosen_hidden: Tuple[int, ...]) -> Dict[str, object]:
    """D5 : Deux volets distincts — (1) modèles entraînés sur 2 composantes PCA ; (2) modèle 30D projeté."""
    pca = PCA(n_components=2, random_state=42)
    Z_tr = pca.fit_transform(data.X_train)
    Z_va = pca.transform(data.X_val)
    evr = pca.explained_variance_ratio_

    # Volet 1 : Modèles entraînés UNIQUEMENT sur ces 2 composantes PCA
    m_lin_2d = MLP(n_features=2, hidden_layers=(), optimizer="adam", lr=0.05, batch_size=32, epochs=200, seed=42)
    m_lin_2d.fit(Z_tr, data.y_train, Z_va, data.y_val)
    acc_lin_2d = m_lin_2d.accuracy(Z_va, data.y_val)

    m_mlp_2d = MLP(n_features=2, hidden_layers=(32, 16), activation="relu", init_method="he", optimizer="adam", lr=0.005, batch_size=32, epochs=300, early_stopping=True, patience=20, seed=42)
    m_mlp_2d.fit(Z_tr, data.y_train, Z_va, data.y_val)
    acc_mlp_2d = m_mlp_2d.accuracy(Z_va, data.y_val)

    xx, yy = np.meshgrid(
        np.linspace(Z_tr[:, 0].min() - 1.0, Z_tr[:, 0].max() + 1.0, 220),
        np.linspace(Z_tr[:, 1].min() - 1.0, Z_tr[:, 1].max() + 1.0, 220),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, mdl, title in [
        (axes[0], m_lin_2d, f"Modèle linéaire sur PCA 2D uniquement\nVal Acc = {acc_lin_2d:.3f}"),
        (axes[1], m_mlp_2d, f"MLP (32, 16) sur PCA 2D uniquement\nVal Acc = {acc_mlp_2d:.3f}"),
    ]:
        zz = mdl.predict_proba(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.5)
        ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.5)
        ax.scatter(Z_va[data.y_val == 0, 0], Z_va[data.y_val == 0, 1], c="#2a9d8f", edgecolors="k", s=38, label="Bénin (0)")
        ax.scatter(Z_va[data.y_val == 1, 0], Z_va[data.y_val == 1, 1], c="#e63946", edgecolors="k", s=38, label="Malin (1)")
        ax.set_title(title)
        ax.set_xlabel(f"PC1 ({evr[0]*100:.1f} % var.)")
        ax.set_ylabel(f"PC2 ({evr[1]*100:.1f} % var.)")
        ax.legend()
        ax.grid(True, alpha=0.2)

    fig.suptitle(
        f"Volet 1 — Frontières de modèles entraînés sur 2 composantes PCA ({sum(evr)*100:.1f} % var. expliquée)\n"
        "(Attention : ce ne sont PAS les frontières du modèle à 30 variables)",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_4_pca_2d_models.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # Volet 2 : Visualisation complémentaire du modèle à 30 features retenu
    proba_30d = chosen_model_30d.predict_proba(data.X_val)
    pred_30d = (proba_30d >= 0.5).astype(int)
    correct = pred_30d == data.y_val

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    # Projection PCA des points de validation colorée par classe et erreurs
    ax = axes[0]
    for cls, mk, lbl in [(0, "o", "Bénin (0)"), (1, "^", "Malin (1)")]:
        idx_ok = (data.y_val == cls) & correct
        ax.scatter(Z_va[idx_ok, 0], Z_va[idx_ok, 1], c="#2a9d8f" if cls == 0 else "#457b9d", marker=mk, s=45, alpha=0.8, label=f"{lbl} — correct")
    idx_err = ~correct
    if np.any(idx_err):
        ax.scatter(Z_va[idx_err, 0], Z_va[idx_err, 1], c="#e63946", marker="X", s=120, edgecolors="black", zorder=5, label=f"Erreurs ({int(idx_err.sum())})")
    ax.set_title(f"Projection PCA de la Validation — Erreurs du MLP 30D {chosen_hidden}")
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f} % var.)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f} % var.)")
    ax.legend()
    ax.grid(True, alpha=0.25)

    # Histogramme des probabilités prédites par classe réelle
    ax2 = axes[1]
    ax2.hist(proba_30d[data.y_val == 0], bins=15, alpha=0.7, color="#2a9d8f", label="Bénin réel (y=0)")
    ax2.hist(proba_30d[data.y_val == 1], bins=15, alpha=0.7, color="#e63946", label="Malin réel (y=1)")
    ax2.axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="Seuil 0,5")
    ax2.set_title(f"Distribution des probabilités prédites — MLP 30D {chosen_hidden}")
    ax2.set_xlabel("Probabilité prédite P(Malin | x)")
    ax2.set_ylabel("Effectif (Validation)")
    ax2.legend()
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Volet 2 — Diagnostic visuel du modèle MLP retenu à 30 variables (Validation)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_5_30d_model_pca_and_probs.png", dpi=FIGURE_DPI)
    plt.close(fig)

    return {
        "pca_explained_variance_ratio": [float(evr[0]), float(evr[1])],
        "pca_2d_linear_val_acc": acc_lin_2d,
        "pca_2d_mlp_val_acc": acc_mlp_2d,
        "model_30d_val_errors": int(idx_err.sum()),
    }


def _run_d6_init_signal_3hidden(data) -> List[Dict[str, object]]:
    """D6 : Diagnostic d'initialisation sur réseau à 3 couches cachées (64, 32, 16) avec ReLU."""
    rows = []
    X_col = data.X_train.T
    y_col = data.y_train.reshape(1, -1).astype(np.float64)

    for init_m in ["random", "xavier", "he"]:
        m = MLP(
            n_features=data.X_train.shape[1],
            hidden_layers=(64, 32, 16),
            activation="relu",
            init_method=init_m,
            init_std=0.01,
            seed=42,
        )
        _, cache = m.forward_with_cache(X_col, training=False)
        gw, _ = m.backward(cache, y_col)
        a_list = cache["a_list"]  # [X, a1, a2, a3, logits]
        rows.append(
            {
                "init_method": init_m,
                "std_a1": float(np.std(a_list[1])),
                "std_a2": float(np.std(a_list[2])),
                "std_a3": float(np.std(a_list[3])),
                "grad_norm_w1": float(np.linalg.norm(gw[0])),
                "grad_norm_w2": float(np.linalg.norm(gw[1])),
                "grad_norm_w3": float(np.linalg.norm(gw[2])),
                "grad_norm_w4": float(np.linalg.norm(gw[3])),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "part_d6_init_signal_3hidden.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    layers_a = [1, 2, 3]
    layers_w = [1, 2, 3, 4]
    colors = {"random": "#e63946", "xavier": "#2a9d8f", "he": "#1d3557"}

    for _, r in df.iterrows():
        im = str(r["init_method"])
        axes[0].plot(layers_a, [r["std_a1"], r["std_a2"], r["std_a3"]], "o-", label=im, color=colors[im], linewidth=2)
        axes[1].plot(layers_w, [r["grad_norm_w1"], r["grad_norm_w2"], r["grad_norm_w3"], r["grad_norm_w4"]], "s-", label=im, color=colors[im], linewidth=2)

    axes[0].set_yscale("log")
    axes[0].set_title("Écart-type des activations par couche cachée (ReLU)")
    axes[0].set_xlabel("Couche cachée")
    axes[0].set_ylabel("Écart-type (échelle log)")
    axes[0].set_xticks(layers_a)
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].set_yscale("log")
    axes[1].set_title("Norme de Frobenius du gradient ||dW_l||_F au 1er pas")
    axes[1].set_xlabel("Couche")
    axes[1].set_ylabel("||dW_l||_F (échelle log)")
    axes[1].set_xticks(layers_w)
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("Partie D6 — Propagation du signal à l'initialisation (réseau 30→64→32→16→1)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_6_init_signal_propagation.png", dpi=FIGURE_DPI)
    plt.close(fig)
    return rows


def run_part_d() -> Dict[str, object]:
    """Exécute toute la Partie D (D1 à D6)."""
    data = prepare_data()
    df_d1, chosen_hidden, chosen_model = _run_d1_architectures(data)
    d2 = _run_d2_nonlinearity(data)
    d3 = _run_d3_xor()
    d4 = _run_d4_make_moons()
    d5 = _run_d5_pca_2d_and_30d(data, chosen_model, chosen_hidden)
    d6 = _run_d6_init_signal_3hidden(data)

    res = {
        "d1_architectures": df_d1.to_dict(orient="records"),
        "d1_chosen_hidden_layers": list(chosen_hidden),
        "d2_nonlinearity": d2,
        "d3_xor": d3,
        "d4_moons": d4,
        "d5_pca": d5,
        "d6_init_signal": d6,
    }
    with open(RESULTS_DIR / "part_d_summary.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res


if __name__ == "__main__":
    print(json.dumps(run_part_d(), indent=2, ensure_ascii=False))
