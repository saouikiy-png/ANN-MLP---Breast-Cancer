"""Phase 7 — Partie E : Underfitting, bon ajustement, overfitting, Loss vs Accuracy, learning curve et gel du protocole de test."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedShuffleSplit

from src.ann import SingleLayerANN
from src.config import EXPERIMENT_SEEDS, FIGURE_DPI, FIGURES_DIR, RESULTS_DIR
from src.data import prepare_data
from src.metrics import compute_binary_metrics
from src.mlp import MLP


def _padded_mean_std(seqs: List[List[float]]) -> Tuple[np.ndarray, np.ndarray]:
    max_len = max(len(s) for s in seqs)
    arr = np.full((len(seqs), max_len), np.nan, dtype=np.float64)
    for i, s in enumerate(seqs):
        arr[i, : len(s)] = s
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)


def _run_e1_e2_regimes(data) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """E1 & E2 : Sous-apprentissage, bon ajustement, surapprentissage (+ variante 15 % train)."""
    regimes = [
        {
            "name": "Sous-apprentissage (2 neur., 10 ep.)",
            "hidden": (2,),
            "epochs": 10,
            "early_stopping": False,
            "train_frac": 1.0,
        },
        {
            "name": "Bon ajustement (32 neur., ES pat.=20)",
            "hidden": (32,),
            "epochs": 300,
            "early_stopping": True,
            "train_frac": 1.0,
        },
        {
            "name": "Surapprentissage (32 neur., 300 ep.)",
            "hidden": (32,),
            "epochs": 300,
            "early_stopping": False,
            "train_frac": 1.0,
        },
        {
            "name": "Surapprentissage (32 neur., 15% train)",
            "hidden": (32,),
            "epochs": 300,
            "early_stopping": False,
            "train_frac": 0.15,
        },
    ]

    all_histories: Dict[str, List[Dict[str, List[float]]]] = {}
    summary_rows: List[Dict[str, object]] = []
    best_known_val_loss = 0.074091  # meilleur val_loss connu pour (32,) en D1

    for reg in regimes:
        name = str(reg["name"])
        all_histories[name] = []
        seed_rows = []
        for seed in EXPERIMENT_SEEDS:
            if reg["train_frac"] < 1.0:
                sss = StratifiedShuffleSplit(n_splits=1, train_size=float(reg["train_frac"]), random_state=seed)
                idx_sub, _ = next(sss.split(data.X_train, data.y_train))
                X_tr, y_tr = data.X_train[idx_sub], data.y_train[idx_sub]
            else:
                X_tr, y_tr = data.X_train, data.y_train

            m = MLP(
                n_features=data.X_train.shape[1],
                hidden_layers=reg["hidden"],
                activation="relu",
                init_method="he",
                optimizer="adam",
                lr=0.001,
                batch_size=min(32, len(X_tr)),
                epochs=int(reg["epochs"]),
                early_stopping=bool(reg["early_stopping"]),
                patience=20,
                min_delta=1e-4,
                seed=seed,
            )
            hist = m.fit(X_tr, y_tr, data.X_val, data.y_val)
            all_histories[name].append(hist)

            eval_idx = (m.best_epoch - 1) if (reg["early_stopping"] and m.best_epoch is not None) else (len(hist["val_loss"]) - 1)
            tr_l = hist["train_loss"][eval_idx]
            va_l = hist["val_loss"][eval_idx]
            va_min = float(np.min(hist["val_loss"]))
            ep_min = int(np.argmin(hist["val_loss"]) + 1)
            met = compute_binary_metrics(data.y_val, m.predict_proba(data.X_val))

            seed_rows.append(
                {
                    "train_loss": tr_l,
                    "val_loss": va_l,
                    "val_loss_min": va_min,
                    "ep_min": ep_min,
                    "gap": va_l - tr_l,
                    "acc": met["accuracy"],
                    "f1": met["f1"],
                    "auc": met["auc"],
                    "still_decreasing": len(hist["val_loss"]) >= 3 and hist["val_loss"][-1] < hist["val_loss"][-2],
                }
            )

        df_s = pd.DataFrame(seed_rows)
        vl_mean = float(df_s["val_loss"].mean())
        vl_min_mean = float(df_s["val_loss_min"].mean())
        tl_mean = float(df_s["train_loss"].mean())

        # Verdict quantitatif selon critères déclarés AVANT l'analyse
        if vl_mean > best_known_val_loss * 1.20 and tl_mean > 0.15 and bool(df_s["still_decreasing"].mean() >= 0.6):
            verdict = "Underfitting"
        elif vl_mean > vl_min_mean * 1.25 and tl_mean < 0.05:
            verdict = "Overfitting"
        else:
            verdict = "Bon ajustement"

        summary_rows.append(
            {
                "Régime": name,
                "train_loss_mean": tl_mean,
                "val_loss_mean": vl_mean,
                "val_loss_std": float(df_s["val_loss"].std(ddof=1)),
                "val_loss_min_mean": vl_min_mean,
                "ep_min_mean": float(df_s["ep_min"].mean()),
                "gap_val_train_mean": float(df_s["gap"].mean()),
                "val_acc_mean": float(df_s["acc"].mean()),
                "val_f1_mean": float(df_s["f1"].mean()),
                "val_auc_mean": float(df_s["auc"].mean()),
                "Verdict quantitatif": verdict,
            }
        )

    df_e2 = pd.DataFrame(summary_rows)
    df_e2.to_csv(RESULTS_DIR / "part_e2_regimes_table_val.csv", index=False, encoding="utf-8-sig")

    # Figure 7.1 : 3 régimes (courbes réelles Loss + Accuracy, seeds en transparence + moyenne ± std)
    main_3 = [
        "Sous-apprentissage (2 neur., 10 ep.)",
        "Bon ajustement (32 neur., ES pat.=20)",
        "Surapprentissage (32 neur., 300 ep.)",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for col_idx, name in enumerate(main_3):
        h_list = all_histories[name]
        tr_l_m, tr_l_s = _padded_mean_std([h["train_loss"] for h in h_list])
        va_l_m, va_l_s = _padded_mean_std([h["val_loss"] for h in h_list])
        tr_a_m, tr_a_s = _padded_mean_std([h["train_acc"] for h in h_list])
        va_a_m, va_a_s = _padded_mean_std([h["val_acc"] for h in h_list])
        ep = np.arange(1, len(tr_l_m) + 1)

        ax_l = axes[0, col_idx]
        ax_a = axes[1, col_idx]
        for h in h_list:
            e_s = np.arange(1, len(h["train_loss"]) + 1)
            ax_l.plot(e_s, h["train_loss"], color="#1d3557", alpha=0.18, linewidth=1)
            ax_l.plot(e_s, h["val_loss"], color="#e63946", alpha=0.18, linewidth=1)
            ax_a.plot(e_s, h["train_acc"], color="#1d3557", alpha=0.18, linewidth=1)
            ax_a.plot(e_s, h["val_acc"], color="#e63946", alpha=0.18, linewidth=1)

        ax_l.plot(ep, tr_l_m, color="#1d3557", linewidth=2.2, label="Train Loss")
        ax_l.plot(ep, va_l_m, color="#e63946", linewidth=2.2, label="Validation Loss")
        min_ep = int(np.nanargmin(va_l_m) + 1)
        ax_l.axvline(min_ep, color="gray", linestyle="--", linewidth=1.1)
        ax_l.annotate(
            f"min val\n(ep. {min_ep})",
            xy=(min_ep, va_l_m[min_ep - 1]),
            xytext=(min_ep + max(1, int(len(ep) * 0.08)), min(0.6, va_l_m[min_ep - 1] + 0.12)),
            arrowprops={"arrowstyle": "->", "color": "gray"},
            fontsize=8.5,
        )
        ax_l.set_title(name, fontsize=10.5)
        ax_l.set_ylabel("BCE Loss")
        ax_l.set_ylim(0.0, 0.72)
        ax_l.legend(loc="upper right", fontsize=8.5)
        ax_l.grid(True, alpha=0.25)

        ax_a.plot(ep, tr_a_m, color="#1d3557", linewidth=2.2, label="Train Accuracy")
        ax_a.plot(ep, va_a_m, color="#e63946", linewidth=2.2, label="Validation Accuracy")
        ax_a.set_xlabel("Époque")
        ax_a.set_ylabel("Accuracy")
        ax_a.set_ylim(0.55, 1.02)
        ax_a.legend(loc="lower right", fontsize=8.5)
        ax_a.grid(True, alpha=0.25)

    fig.suptitle("Partie E1 — Courbes réelles des 3 régimes (MLP 30→32→1 / 30→2→1, 5 seeds)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_1_three_regimes_loss_acc.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # Figure 7.2 : Effet de la taille du train sur le surapprentissage (100 % vs 15 % train)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, name, title in [
        (axes[0], "Surapprentissage (32 neur., 300 ep.)", "100 % Train (n = 398), 300 epochs"),
        (axes[1], "Surapprentissage (32 neur., 15% train)", "15 % Train stratifié (n = 59), 300 epochs"),
    ]:
        h_list = all_histories[name]
        tr_m, _ = _padded_mean_std([h["train_loss"] for h in h_list])
        va_m, _ = _padded_mean_std([h["val_loss"] for h in h_list])
        ep = np.arange(1, 301)
        ax.plot(ep, tr_m, color="#1d3557", linewidth=2.1, label="Train Loss")
        ax.plot(ep, va_m, color="#e63946", linewidth=2.1, label="Validation Loss")
        ax.set_title(title)
        ax.set_xlabel("Époque")
        ax.set_ylabel("BCE Loss")
        ax.set_ylim(0.0, 0.7)
        ax.legend()
        ax.grid(True, alpha=0.25)

    fig.suptitle("Partie E1 — Effet de la taille d'entraînement sur le surapprentissage (moyenne 5 seeds)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_2_overfitting_15pct_train.png", dpi=FIGURE_DPI)
    plt.close(fig)

    return df_e2, {"regimes": summary_rows}


def _run_e3_loss_vs_accuracy(data) -> Dict[str, object]:
    """E3 : Évolution par epoch de val_loss, Accuracy, F1, Brier score + histogramme des probabilités."""
    m = MLP(
        n_features=data.X_train.shape[1],
        hidden_layers=(32,),
        activation="relu",
        init_method="he",
        optimizer="adam",
        lr=0.001,
        batch_size=32,
        epochs=300,
        early_stopping=False,
        seed=42,
    )
    X_tr, y_tr = data.X_train, data.y_train
    n_samples = X_tr.shape[0]
    val_losses, val_accs, val_f1s, val_briers = [], [], [], []
    best_val = float("inf")
    best_ep = 1
    proba_best = None

    for ep_idx in range(1, 301):
        perm = m.rng.permutation(n_samples)
        for start in range(0, n_samples, 32):
            b = perm[start : start + 32]
            _, cache = m.forward_with_cache(X_tr[b].T, training=True)
            gw, gb = m.backward(cache, y_tr[b].reshape(1, -1))
            m.optimizer.step(m.weights + m.biases, gw + gb)
        vl, _ = m.compute_losses(data.X_val, data.y_val)
        pr = m.predict_proba(data.X_val)
        met = compute_binary_metrics(data.y_val, pr)
        brier = float(brier_score_loss(data.y_val, pr))
        val_losses.append(vl)
        val_accs.append(met["accuracy"])
        val_f1s.append(met["f1"])
        val_briers.append(brier)
        if vl < best_val:
            best_val = vl
            best_ep = ep_idx
            proba_best = pr.copy()

    proba_final = m.predict_proba(data.X_val)

    # Figure 7.3 : Loss vs Accuracy/F1/Brier + histogrammes des probabilités (best_ep vs epoch 300)
    ep_axis = np.arange(1, 301)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    ax0 = axes[0]
    ax0.plot(ep_axis, val_losses, color="#e63946", linewidth=2.0, label="Validation Loss (BCE)")
    ax0.plot(ep_axis, val_briers, color="#8338ec", linewidth=1.8, linestyle="--", label="Brier Score")
    ax0.axvline(best_ep, color="gray", linestyle=":", linewidth=1.2)
    ax0.set_title("Loss & Brier Score (Validation, seed=42)")
    ax0.set_xlabel("Époque")
    ax0.set_ylabel("Erreur probabiliste")
    ax0.legend(loc="upper left", fontsize=8.5)
    ax0.grid(True, alpha=0.25)

    ax0_r = ax0.twinx()
    ax0_r.plot(ep_axis, val_accs, color="#1d3557", linewidth=1.8, label="Accuracy")
    ax0_r.plot(ep_axis, val_f1s, color="#2a9d8f", linewidth=1.6, linestyle="-.", label="F1-score")
    ax0_r.set_ylabel("Accuracy / F1")
    ax0_r.set_ylim(0.85, 1.01)
    ax0_r.legend(loc="lower right", fontsize=8.5)

    for ax, probs, title in [
        (axes[1], proba_best, f"Probabilités au meilleur epoch (ep. {best_ep})"),
        (axes[2], proba_final, "Probabilités à l'epoch final (ep. 300)"),
    ]:
        ax.hist(probs[data.y_val == 0], bins=15, alpha=0.7, color="#2a9d8f", label="Bénin (0)")
        ax.hist(probs[data.y_val == 1], bins=15, alpha=0.7, color="#e63946", label="Malin (1)")
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1.1)
        ax.set_title(title)
        ax.set_xlabel("P(Malin | x)")
        ax.set_ylabel("Effectif")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Partie E3 — Pourquoi Loss/Brier divergent alors que l'Accuracy reste stable (surapprentissage)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_3_loss_vs_accuracy_brier.png", dpi=FIGURE_DPI)
    plt.close(fig)

    out = {
        "best_epoch_seed42": best_ep,
        "best_val_loss": float(best_val),
        "best_val_acc": float(val_accs[best_ep - 1]),
        "best_val_brier": float(val_briers[best_ep - 1]),
        "final_val_loss": float(val_losses[-1]),
        "final_val_acc": float(val_accs[-1]),
        "final_val_brier": float(val_briers[-1]),
    }
    with open(RESULTS_DIR / "part_e3_overfit_best_vs_final.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


def _run_e4_learning_curve(data) -> pd.DataFrame:
    """E4 : Learning curve par taille emboîtée {10, 20, 40, 60, 80, 100 %} du train, modèles neufs."""
    fracs = [0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
    rows = []

    for seed in EXPERIMENT_SEEDS:
        # Sous-échantillons stratifiés emboîtés : on permute par classe puis on prend les préfixes
        rng = np.random.default_rng(seed)
        idx_0 = rng.permutation(np.where(data.y_train == 0)[0])
        idx_1 = rng.permutation(np.where(data.y_train == 1)[0])

        for frac in fracs:
            n0 = max(2, int(round(frac * len(idx_0))))
            n1 = max(2, int(round(frac * len(idx_1))))
            sub_idx = np.concatenate([idx_0[:n0], idx_1[:n1]])
            rng.shuffle(sub_idx)
            X_sub, y_sub = data.X_train[sub_idx], data.y_train[sub_idx]

            # (i) ANN 0 couche (GD full-batch lr=0.5, 300 epochs)
            ann = SingleLayerANN(n_features=data.X_train.shape[1], lr=0.5, epochs=300, batch_size=None, seed=seed)
            ann.fit(X_sub, y_sub, data.X_val, data.y_val)
            m_ann_tr = compute_binary_metrics(y_sub, ann.predict_proba(X_sub))
            m_ann_va = compute_binary_metrics(data.y_val, ann.predict_proba(data.X_val))
            rows.append(
                {
                    "model": "ANN 0 couche",
                    "frac": frac,
                    "n_train": len(X_sub),
                    "seed": seed,
                    "train_loss": ann.compute_cost(X_sub, y_sub),
                    "val_loss": ann.compute_cost(data.X_val, data.y_val),
                    "train_f1": m_ann_tr["f1"],
                    "val_f1": m_ann_va["f1"],
                }
            )

            # (ii) MLP (32) neuf
            mlp = MLP(
                n_features=data.X_train.shape[1],
                hidden_layers=(32,),
                activation="relu",
                init_method="he",
                optimizer="adam",
                lr=0.001,
                batch_size=min(32, len(X_sub)),
                epochs=300,
                early_stopping=True,
                patience=20,
                min_delta=1e-4,
                seed=seed,
            )
            mlp.fit(X_sub, y_sub, data.X_val, data.y_val)
            tr_l, _ = mlp.compute_losses(X_sub, y_sub)
            va_l, _ = mlp.compute_losses(data.X_val, data.y_val)
            m_mlp_tr = compute_binary_metrics(y_sub, mlp.predict_proba(X_sub))
            m_mlp_va = compute_binary_metrics(data.y_val, mlp.predict_proba(data.X_val))
            rows.append(
                {
                    "model": "MLP (32)",
                    "frac": frac,
                    "n_train": len(X_sub),
                    "seed": seed,
                    "train_loss": tr_l,
                    "val_loss": va_l,
                    "train_f1": m_mlp_tr["f1"],
                    "val_f1": m_mlp_va["f1"],
                }
            )

    df_raw = pd.DataFrame(rows)
    df_sum = df_raw.groupby(["model", "frac", "n_train"], as_index=False).agg(
        train_loss_mean=("train_loss", "mean"),
        train_loss_std=("train_loss", "std"),
        val_loss_mean=("val_loss", "mean"),
        val_loss_std=("val_loss", "std"),
        train_f1_mean=("train_f1", "mean"),
        train_f1_std=("train_f1", "std"),
        val_f1_mean=("val_f1", "mean"),
        val_f1_std=("val_f1", "std"),
    )
    df_sum.to_csv(RESULTS_DIR / "part_e4_learning_curve_val.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, mdl_name, title in [
        (axes[0], "ANN 0 couche", "ANN 0 couche (GD full-batch, lr=0,5)"),
        (axes[1], "MLP (32)", "MLP (30→32→1, ReLU, Adam, Early Stopping)"),
    ]:
        sub = df_sum[df_sum["model"] == mdl_name].sort_values("n_train")
        x = sub["n_train"].values
        ax.plot(x, sub["train_loss_mean"], "o-", color="#1d3557", label="Train Loss")
        ax.fill_between(x, sub["train_loss_mean"] - sub["train_loss_std"], sub["train_loss_mean"] + sub["train_loss_std"], color="#1d3557", alpha=0.14)
        ax.plot(x, sub["val_loss_mean"], "s-", color="#e63946", label="Validation Loss")
        ax.fill_between(x, sub["val_loss_mean"] - sub["val_loss_std"], sub["val_loss_mean"] + sub["val_loss_std"], color="#e63946", alpha=0.14)
        ax.set_title(title)
        ax.set_xlabel("Taille du jeu d'entraînement (sous-ensembles emboîtés)")
        ax.set_ylabel("BCE Loss")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.25)

    fig.suptitle("Partie E4 — Courbes d'apprentissage (modèles neufs, Validation fixe n = 85)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_4_learning_curve_ann_vs_mlp.png", dpi=FIGURE_DPI)
    plt.close(fig)
    return df_sum


def _run_e6_freeze_protocol(data) -> Dict[str, object]:
    """E6 : Courbe Recall/Précision/F2 vs seuil sur Validation + gel SHA-256 du protocole de test."""
    # Courbe de sensibilité au seuil sur la validation (seed=42) pour les deux modèles déclarés
    ann = SingleLayerANN(n_features=data.X_train.shape[1], lr=0.5, epochs=300, batch_size=None, seed=42)
    ann.fit(data.X_train, data.y_train, data.X_val, data.y_val)
    p_ann_val = ann.predict_proba(data.X_val)

    mlp = MLP(
        n_features=data.X_train.shape[1],
        hidden_layers=(32,),
        activation="relu",
        init_method="he",
        optimizer="adam",
        lr=0.001,
        batch_size=32,
        epochs=300,
        early_stopping=True,
        patience=20,
        min_delta=1e-4,
        seed=42,
    )
    mlp.fit(data.X_train, data.y_train, data.X_val, data.y_val)
    p_mlp_val = mlp.predict_proba(data.X_val)

    def _f2(y_t: np.ndarray, probs: np.ndarray, thr: float) -> Tuple[float, float, float]:
        pred = (probs >= thr).astype(int)
        tp = int(np.sum((pred == 1) & (y_t == 1)))
        fp = int(np.sum((pred == 1) & (y_t == 0)))
        fn = int(np.sum((pred == 0) & (y_t == 1)))
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        denom = 4.0 * prec + rec
        f2 = (5.0 * prec * rec / denom) if denom > 0 else 0.0
        return prec, rec, f2

    thrs = np.linspace(0.05, 0.95, 91)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, probs, title in [
        (axes[0], p_ann_val, "ANN 0 couche (seed=42, Validation)"),
        (axes[1], p_mlp_val, "MLP (32) (seed=42, Validation)"),
    ]:
        precs, recs, f2s = zip(*[_f2(data.y_val, probs, float(t)) for t in thrs])
        ax.plot(thrs, recs, label="Recall (Malin)", color="#e63946", linewidth=2)
        ax.plot(thrs, precs, label="Precision (Malin)", color="#1d3557", linewidth=2)
        ax.plot(thrs, f2s, label="F2-score", color="#2a9d8f", linewidth=2, linestyle="--")
        ax.axvline(0.5, color="gray", linestyle=":", label="Seuil 0,5")
        ax.set_title(title)
        ax.set_xlabel("Seuil de décision τ")
        ax.set_ylabel("Score sur Validation")
        ax.legend()
        ax.grid(True, alpha=0.25)

    fig.suptitle("Partie E6 — Sensibilité Recall / Precision / F2 selon le seuil (Validation)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_5_threshold_sensitivity_val.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # Gel du protocole de test (sans accéder au test)
    from src.config import PROJECT_ROOT

    def _sha256_file(path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    watched_files: Dict[str, str] = {}
    for p in sorted((PROJECT_ROOT / "src").glob("*.py")):
        watched_files[f"src/{p.name}"] = _sha256_file(p)
    watched_files["results/split_indices.npz"] = _sha256_file(RESULTS_DIR / "split_indices.npz")
    watched_files["requirements.txt"] = _sha256_file(PROJECT_ROOT / "requirements.txt")

    declaration = {
        "version": "1.1",
        "frozen_before_test_access": True,
        "primary_model": {
            "id": "mlp_32",
            "role": "Modèle principal du devoir",
            "description": "MLP retenu en D1 (30->32->1, ReLU, init He, Adam lr=0.001, batch_size=32, max 300 epochs, Early Stopping patience=20)",
            "justification": (
                "Meilleure val_loss moyenne parmi les architectures à couche cachée (0.0741 ± 0.0045, 1025 paramètres). "
                "L'ANN à 0 couche est statistiquement équivalent sur validation (Δ=+0.0013±0.0056) et reste évalué comme référence."
            ),
        },
        "reference_model": {
            "id": "ann_1layer",
            "role": "Modèle de référence linéaire (0 couche cachée)",
            "description": "ANN à une couche de référence (30->1, sigmoïde, GD full-batch, lr=0.5, 300 epochs, init Xavier)",
        },
        "models": [
            {
                "id": "ann_1layer",
                "description": "ANN à une couche de référence (30->1, sigmoïde, GD full-batch, lr=0.5, 300 epochs, init Xavier)",
            },
            {
                "id": "mlp_32",
                "description": "MLP retenu en D1 (30->32->1, ReLU, init He, Adam lr=0.001, batch_size=32, max 300 epochs, Early Stopping patience=20)",
            },
        ],
        "descriptive_appendix_5_activations": {
            "label": "produit après la sélection, non utilisé pour le choix",
            "architecture": "30->32->16->1",
            "init_method": "he",
            "optimizer": "adam",
            "lr": 0.001,
            "batch_size": 32,
            "epochs": 300,
            "early_stopping_patience": 20,
            "activations": ["sigmoid", "tanh", "relu", "leaky_relu", "elu"],
            "seeds": EXPERIMENT_SEEDS,
            "threshold": 0.5,
        },
        "immutability_rule": (
            "Aucun modèle, hyperparamètre, seuil ou critère ne sera modifié après la lecture des résultats de test. "
            "En cas de crash technique avant l'obtention des résultats, toute correction est documentée dans le rapport."
        ),
        "file_sha256": watched_files,
        "seeds": EXPERIMENT_SEEDS,
        "representative_seed_for_plots": 42,
        "threshold_selection_rule": (
            "Pour chaque modèle et chaque seed, le seuil τ* est choisi sur la VALIDATION en maximisant le F2-score "
            "parmi les milieux des probabilités distinctes triées (en cas d'égalité, le plus proche de 0.5). "
            "Le seuil 0.5 est également rapporté à titre descriptif."
        ),
        "test_metrics": [
            "test_loss_bce", "accuracy", "precision", "recall", "specificity",
            "f1", "f2", "error_rate", "auc", "average_precision", "brier_score", "tp", "tn", "fp", "fn"
        ],
        "test_figures": [
            "Matrice de confusion (seed=42)",
            "Courbe ROC + AUC (seed=42)",
            "Courbe Precision-Recall + AP (seed=42)",
            "Courbe de calibration + Brier score (seed=42)",
        ],
        "bootstrap_plan": {
            "n_resamples": 2000,
            "confidence_level": 0.95,
            "seed": 42,
            "method": "percentile_bootstrap_on_test_set",
        },
    }
    decl_path = RESULTS_DIR / "test_protocol_declaration.json"
    decl_bytes = json.dumps(declaration, indent=2, ensure_ascii=False).encode("utf-8")
    decl_path.write_bytes(decl_bytes)
    sha256 = hashlib.sha256(decl_bytes).hexdigest()

    return {"declaration_path": str(decl_path), "sha256": sha256}


def run_part_e() -> Dict[str, object]:
    """Exécute toute la Phase 7 (E1 à E6)."""
    data = prepare_data()
    df_e2, e1_info = _run_e1_e2_regimes(data)
    e3 = _run_e3_loss_vs_accuracy(data)
    df_e4 = _run_e4_learning_curve(data)
    e6 = _run_e6_freeze_protocol(data)

    # E5 : Notes structurées pour Questions 10 et 11
    q10_q11 = {
        "question_10_regimes": (
            "Underfitting : train_loss et val_loss restent élevées (>20% au-dessus du meilleur modèle) et continuent de décroître en fin de budget. "
            "Bon ajustement : val_loss proche de son minimum, écart train-val faible et métriques de validation stables. "
            "Overfitting : train_loss descend vers 0 tandis que val_loss remonte nettement (>1,25x son minimum) après un minimum précoce."
        ),
        "question_11_metrics": (
            "Dans un contexte médical (dépistage du cancer du sein), le Recall sur la classe maligne (sensibilité) est prioritaire "
            "car un faux négatif retarde la prise en charge. L'Accuracy seule est insuffisante : avec 62,7 % de cas bénins, "
            "un classifieur trivial obtiendrait 62,7 % d'accuracy avec 0 % de Recall ; de plus, à seuil fixe 0,5, l'accuracy peut masquer une perte de calibration."
        ),
    }
    with open(RESULTS_DIR / "part_e5_q10_q11_notes.json", "w", encoding="utf-8") as f:
        json.dump(q10_q11, f, indent=2, ensure_ascii=False)

    return {
        "e1_e2": e1_info,
        "e3_loss_vs_acc": e3,
        "e4_learning_curve_rows": len(df_e4),
        "e6_frozen_protocol": e6,
    }


if __name__ == "__main__":
    print(json.dumps(run_part_e(), indent=2, ensure_ascii=False))
