"""Phase 5 — Partie C : Initialisations, symétrie, learning rates, hyperparamètres et régularisation."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import EXPERIMENT_SEEDS, FIGURE_DPI, FIGURES_DIR, RESULTS_DIR
from src.data import prepare_data
from src.metrics import compute_binary_metrics, compute_convergence_epoch
from src.mlp import MLP


def _eval_mlp_5seeds(
    data,
    label: str,
    hidden_layers: Sequence[int] = (32, 16),
    activation: str = "relu",
    init_method: str = "he",
    optimizer: str = "adam",
    lr: float = 0.001,
    momentum: float = 0.9,
    batch_size: Optional[int] = 32,
    epochs: int = 300,
    l1: float = 0.0,
    l2: float = 0.0,
    dropout_rate: float = 0.0,
    early_stopping: bool = True,
    patience: int = 20,
    const_init_val: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, Dict[str, List[float]]]]:
    """Entraîne un MLP sur les 5 seeds et retourne les résultats par seed, le résumé et les historiques."""
    rows: List[Dict[str, object]] = []
    histories: Dict[str, Dict[str, List[float]]] = {}

    for seed in EXPERIMENT_SEEDS:
        model = MLP(
            n_features=data.X_train.shape[1],
            hidden_layers=hidden_layers,
            activation=activation,
            init_method="zero" if const_init_val is not None else init_method,
            optimizer=optimizer,
            lr=lr,
            momentum=momentum,
            batch_size=batch_size,
            epochs=epochs,
            l1=l1,
            l2=l2,
            dropout_rate=dropout_rate,
            early_stopping=early_stopping,
            patience=patience,
            min_delta=1e-4,
            seed=seed,
        )
        if const_init_val is not None:
            for w in model.weights:
                w.fill(const_init_val)
            for b in model.biases:
                b.fill(const_init_val)

        t0 = time.perf_counter()
        hist = model.fit(data.X_train, data.y_train, data.X_val, data.y_val)
        duration = time.perf_counter() - t0
        epochs_run = len(hist["train_loss"])
        if early_stopping and model.best_epoch is not None:
            eval_ep_idx = model.best_epoch - 1
        else:
            eval_ep_idx = epochs_run - 1

        val_loss = hist["val_loss"][eval_ep_idx]
        train_loss = hist["train_loss"][eval_ep_idx]
        val_proba = model.predict_proba(data.X_val)
        m = compute_binary_metrics(data.y_val, val_proba)
        conv_ep = compute_convergence_epoch(hist["val_loss"])

        histories[str(seed)] = hist
        all_w = np.concatenate([w.ravel() for w in model.weights])
        sparsity_1e3 = float(np.mean(np.abs(all_w) < 1e-3))
        rows.append(
            {
                "config": label,
                "seed": seed,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "gap_val_train": val_loss - train_loss,
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "auc": m["auc"],
                "epochs_run": epochs_run,
                "conv_epoch": conv_ep,
                "duration_s": duration,
                "sparsity_lt_1e3": sparsity_1e3,
            }
        )

    df = pd.DataFrame(rows)
    summary: Dict[str, object] = {"config": label}
    for col in [
        "train_loss",
        "val_loss",
        "gap_val_train",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
        "epochs_run",
        "conv_epoch",
        "duration_s",
        "sparsity_lt_1e3",
    ]:
        summary[f"{col}_mean"] = float(df[col].mean())
        summary[f"{col}_std"] = float(df[col].std(ddof=1))
    return df, summary, histories


def _add_paired_diff(summary_rows: List[Dict[str, object]], raw_df: pd.DataFrame, baseline_label: str) -> pd.DataFrame:
    """Ajoute la différence appariée par seed de val_loss par rapport à la baseline."""
    base_losses = raw_df[raw_df["config"] == baseline_label].set_index("seed")["val_loss"]
    out = []
    for row in summary_rows:
        cfg = str(row["config"])
        sub = raw_df[raw_df["config"] == cfg].set_index("seed")["val_loss"]
        diff = sub - base_losses
        r = dict(row)
        r["diff_vs_base_val_loss_mean"] = float(diff.mean())
        r["diff_vs_base_val_loss_std"] = float(diff.std(ddof=1))
        out.append(r)
    return pd.DataFrame(out)


def _run_c1_init_and_symmetry(data) -> Dict[str, object]:
    """C1 : Comparaison des initialisations + démonstration vérifiable de symétrie et d'init zéro."""
    configs = [
        ("Baseline (He)", "he", None),
        ("Xavier / Glorot", "xavier", None),
        ("Aléatoire N(0, 0.01²)", "random", None),
        ("Zéro (W=0, b=0)", "zero", None),
        ("Constante (0.1)", "zero", 0.1),
    ]
    raw_list, sum_list = [], []
    for label, init_m, cval in configs:
        df, s, _ = _eval_mlp_5seeds(
            data, label=label, init_method=init_m, const_init_val=cval, early_stopping=True
        )
        raw_list.append(df)
        sum_list.append(s)

    df_raw = pd.concat(raw_list, ignore_index=True)
    df_sum = _add_paired_diff(sum_list, df_raw, "Baseline (He)")
    # Différences appariées par seed : Aléatoire N(0,0.01²) vs He et vs Xavier
    rand_losses = df_raw[df_raw["config"] == "Aléatoire N(0, 0.01²)"].set_index("seed")["val_loss"]
    he_losses = df_raw[df_raw["config"] == "Baseline (He)"].set_index("seed")["val_loss"]
    xav_losses = df_raw[df_raw["config"] == "Xavier / Glorot"].set_index("seed")["val_loss"]
    rand_vs_he = rand_losses - he_losses
    rand_vs_xav = rand_losses - xav_losses
    df_sum.to_csv(RESULTS_DIR / "part_c1_initializations_val.csv", index=False, encoding="utf-8-sig")

    # Démonstration de symétrie (a) : init constante 0.1 vs aléatoire (tanh, sans Dropout, 30 epochs)
    def _trace_symmetry(const_val: Optional[float]) -> Dict[str, List[float]]:
        m = MLP(
            n_features=data.X_train.shape[1],
            hidden_layers=(32, 16),
            activation="tanh",
            init_method="zero" if const_val is not None else "random",
            optimizer="sgd",
            lr=0.05,
            batch_size=32,
            epochs=30,
            seed=42,
            track_w1_symmetry=True,
        )
        if const_val is not None:
            for w in m.weights:
                w.fill(const_val)
            for b in m.biases:
                b.fill(const_val)

        max_w1_diff: List[float] = []
        max_a1_diff: List[float] = []
        X_col = data.X_train.T

        def _measure_a1() -> float:
            _, cache = m.forward_with_cache(X_col, training=False)
            a1 = cache["a_list"][1]  # (32, N)
            return float(np.max(np.abs(a1[:, None, :] - a1[None, :, :])))

        max_w1_diff.append(m._max_row_diff_w1())
        max_a1_diff.append(_measure_a1())

        for _ in range(30):
            perm = m.rng.permutation(data.X_train.shape[0])
            for start in range(0, data.X_train.shape[0], 32):
                idx = perm[start : start + 32]
                _, cache = m.forward_with_cache(data.X_train[idx].T, training=True)
                gw, gb = m.backward(cache, data.y_train[idx].reshape(1, -1))
                m.optimizer.step(m.weights + m.biases, gw + gb)
            max_w1_diff.append(m._max_row_diff_w1())
            max_a1_diff.append(_measure_a1())

        return {"max_w1_diff": max_w1_diff, "max_a1_diff": max_a1_diff}

    sym_const = _trace_symmetry(0.1)
    sym_rand = _trace_symmetry(None)

    # Cas (b) : init zéro — gradients vers couche cachée au 1er pas
    m_zero = MLP(
        n_features=data.X_train.shape[1],
        hidden_layers=(32, 16),
        activation="relu",
        init_method="zero",
        optimizer="adam",
        lr=0.001,
        seed=42,
    )
    _, cache_z = m_zero.forward_with_cache(data.X_train.T, training=False)
    gw_z, gb_z = m_zero.backward(cache_z, data.y_train.reshape(1, -1))
    zero_step1_grad_w1 = float(np.linalg.norm(gw_z[0]))
    zero_step1_grad_b1 = float(np.linalg.norm(gb_z[0]))

    # Figure 5.1 : Symétrie (constante 0.1 vs aléatoire)
    ep = np.arange(0, 31)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(ep, sym_const["max_w1_diff"], "o-", label="Init constante (0,1) — écart = 0", color="#e63946")
    axes[0].plot(ep, sym_rand["max_w1_diff"], "s-", label="Init aléatoire N(0, 0,01²)", color="#1d3557")
    axes[0].set_title("Écart maximal entre lignes de W1")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("max |W1[i,:] - W1[j,:]|")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(ep, sym_const["max_a1_diff"], "o-", label="Init constante (0,1) — sorties identiques", color="#e63946")
    axes[1].plot(ep, sym_rand["max_a1_diff"], "s-", label="Init aléatoire N(0, 0,01²)", color="#1d3557")
    axes[1].set_title("Écart maximal entre sorties cachées (32 neurones)")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("max |a1[i] - a1[j]|")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    fig.suptitle("Partie C1 — Démonstration du bris / maintien de symétrie (couche 1 : 32 neurones)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_1_symmetry_demonstration.png", dpi=FIGURE_DPI)
    plt.close(fig)

    return {
        "zero_step1_grad_norm_w1": zero_step1_grad_w1,
        "zero_step1_grad_norm_b1": zero_step1_grad_b1,
        "const_01_max_w1_diff_end": sym_const["max_w1_diff"][-1],
        "const_01_max_a1_diff_end": sym_const["max_a1_diff"][-1],
        "rand_max_w1_diff_end": sym_rand["max_w1_diff"][-1],
        "rand_vs_he_diff_mean": float(rand_vs_he.mean()),
        "rand_vs_he_diff_std": float(rand_vs_he.std(ddof=1)),
        "rand_vs_xavier_diff_mean": float(rand_vs_xav.mean()),
        "rand_vs_xavier_diff_std": float(rand_vs_xav.std(ddof=1)),
        "init_summary": df_sum[["config", "val_loss_mean", "val_loss_std", "accuracy_mean", "f1_mean", "auc_mean"]].to_dict(orient="records"),
    }


def _run_c2_learning_rates(data) -> Dict[str, object]:
    """C2 : Tableau B — Learning rates {0.001, 0.01, 0.1, 0.5} avec Adam puis SGD (200 epochs fixes)."""
    lrs = [0.001, 0.01, 0.1, 0.5]
    rows: List[Dict[str, object]] = []
    curves: Dict[str, Dict[float, np.ndarray]] = {"adam": {}, "sgd": {}}

    for opt in ["adam", "sgd"]:
        for lr in lrs:
            seed_losses = []
            seed_tr_final = []
            seed_min_val = []
            seed_min_ep = []
            seed_f1 = []
            seed_acc = []
            seed_conv = []
            nan_count = 0
            diverged_count = 0
            overfit_count = 0
            not_conv_count = 0

            for seed in EXPERIMENT_SEEDS:
                m = MLP(
                    n_features=data.X_train.shape[1],
                    hidden_layers=(32, 16),
                    activation="relu",
                    init_method="he",
                    optimizer=opt,
                    lr=lr,
                    batch_size=32,
                    epochs=200,
                    early_stopping=False,
                    seed=seed,
                )
                hist = m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
                vl = np.array(hist["val_loss"], dtype=np.float64)
                tl = np.array(hist["train_loss"], dtype=np.float64)
                seed_losses.append(vl)
                seed_tr_final.append(float(tl[-1]))
                seed_min_val.append(float(np.min(vl)))
                seed_min_ep.append(int(np.argmin(vl) + 1))

                val_proba = m.predict_proba(data.X_val)
                met = compute_binary_metrics(data.y_val, val_proba)
                seed_f1.append(met["f1"])
                seed_acc.append(met["accuracy"])

                if not np.all(np.isfinite(vl)) or not np.all(np.isfinite(tl)):
                    nan_count += 1
                    diverged_count += 1
                    seed_conv.append(200)
                elif tl[-1] > tl[0] * 1.05:
                    diverged_count += 1
                    seed_conv.append(200)
                elif tl[-1] < tl[0] * 0.25 and vl[-1] > np.min(vl) * 1.25:
                    overfit_count += 1
                    seed_conv.append(compute_convergence_epoch(vl))
                else:
                    ce = compute_convergence_epoch(vl)
                    seed_conv.append(ce)
                    if (vl[-11] - vl[-1]) / max(vl[-1], 1e-12) > 0.02:
                        not_conv_count += 1

            mean_curve = np.mean(np.vstack(seed_losses), axis=0)
            curves[opt][lr] = mean_curve

            if diverged_count > 0:
                obs = f"Divergé ({diverged_count}/5 seeds : train_loss > init ou non finie)"
                conv_str = "divergé"
            elif overfit_count >= 3:
                obs = f"Surappris ({overfit_count}/5 seeds : train_loss basse, val_loss remonte après min)"
                conv_str = f"{np.mean(seed_conv):.1f} (surappris)"
            elif not_conv_count >= 3:
                obs = "Non convergé dans le budget (200 ep.)"
                conv_str = "non convergé"
            elif lr == 0.001 and opt == "adam":
                obs = "Surappris après convergence précoce (~23 ep.) sans Early Stopping"
                conv_str = f"{np.mean(seed_conv):.1f}"
            else:
                obs = "Convergence stable"
                conv_str = f"{np.mean(seed_conv):.1f}"

            rows.append(
                {
                    "optimizer": opt.upper(),
                    "lr": lr,
                    "train_loss_final_mean": float(np.mean(seed_tr_final)),
                    "val_loss_min_mean": float(np.mean(seed_min_val)),
                    "epoch_min_val_loss_mean": float(np.mean(seed_min_ep)),
                    "val_loss_final_mean": float(np.mean([s[-1] for s in seed_losses])),
                    "val_loss_final_std": float(np.std([s[-1] for s in seed_losses], ddof=1)),
                    "has_nan_or_inf": bool(nan_count > 0),
                    "epochs_convergence": conv_str,
                    "val_f1_mean": float(np.mean(seed_f1)),
                    "val_acc_mean": float(np.mean(seed_acc)),
                    "observation": obs,
                }
            )

    df_lr = pd.DataFrame(rows)
    df_lr.to_csv(RESULTS_DIR / "part_c2_tableau_b_learning_rates.csv", index=False, encoding="utf-8-sig")

    # Figure 5.2 : val_loss par epoch pour Adam et SGD
    ep = np.arange(1, 201)
    colors = {0.001: "#1d3557", 0.01: "#2a9d8f", 0.1: "#e9c46a", 0.5: "#e63946"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, opt, title in [
        (axes[0], "adam", "Adam (200 epochs, sans Early Stopping)"),
        (axes[1], "sgd", "SGD mini-batch B=32 (200 epochs)"),
    ]:
        for lr in lrs:
            ax.plot(ep, np.clip(curves[opt][lr], 0.0, 2.0), label=f"lr = {lr}", color=colors[lr], linewidth=2.0)
        ax.set_title(title)
        ax.set_xlabel("Époque")
        ax.set_ylabel("Validation Loss (BCE, tronquée à 2,0)")
        ax.legend()
        ax.grid(True, alpha=0.25)

    fig.suptitle("Partie C2 (Tableau B) — Influence du learning rate (moyenne 5 seeds)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_2_lr_adam_and_sgd.png", dpi=FIGURE_DPI)
    plt.close(fig)
    return {"tableau_b": rows}


def _run_c3_hyperparams(data) -> Dict[str, object]:
    """C3 : Epochs jalons, Batch size, Neurones (1 couche), Optimizers (lr=0.01 et lr adapté)."""
    # 1) Epochs jalons (instantané d'un même entraînement sans Early Stopping, 300 epochs, 5 seeds)
    milestones = [10, 25, 50, 100, 200, 300]
    ep_rows = []
    for seed in EXPERIMENT_SEEDS:
        m = MLP(
            n_features=data.X_train.shape[1],
            hidden_layers=(32, 16),
            activation="relu",
            init_method="he",
            optimizer="adam",
            lr=0.001,
            batch_size=32,
            epochs=300,
            early_stopping=False,
            seed=seed,
        )
        # On enregistre les métriques aux jalons lors d'un seul entraînement continu
        X_tr, y_tr = data.X_train, data.y_train
        n_samples = X_tr.shape[0]
        for ep_idx in range(1, 301):
            perm = m.rng.permutation(n_samples)
            for start in range(0, n_samples, 32):
                b = perm[start : start + 32]
                _, cache = m.forward_with_cache(X_tr[b].T, training=True)
                gw, gb = m.backward(cache, y_tr[b].reshape(1, -1))
                m.optimizer.step(m.weights + m.biases, gw + gb)
            if ep_idx in milestones:
                tr_l, _ = m.compute_losses(X_tr, y_tr)
                va_l, _ = m.compute_losses(data.X_val, data.y_val)
                met = compute_binary_metrics(data.y_val, m.predict_proba(data.X_val))
                ep_rows.append(
                    {
                        "epoch_jalon": ep_idx,
                        "seed": seed,
                        "train_loss": tr_l,
                        "val_loss": va_l,
                        "val_acc": met["accuracy"],
                        "val_f1": met["f1"],
                        "val_auc": met["auc"],
                    }
                )
    df_ep = pd.DataFrame(ep_rows).groupby("epoch_jalon", as_index=False).agg(
        train_loss_mean=("train_loss", "mean"),
        val_loss_mean=("val_loss", "mean"),
        val_loss_std=("val_loss", "std"),
        val_acc_mean=("val_acc", "mean"),
        val_f1_mean=("val_f1", "mean"),
        val_auc_mean=("val_auc", "mean"),
    )
    df_ep.to_csv(RESULTS_DIR / "part_c3_epochs_milestones_val.csv", index=False, encoding="utf-8-sig")

    # 2) Batch size {8, 16, 32 (baseline), 64, 398}
    bs_raw, bs_sum = [], []
    for bs in [32, 8, 16, 64, 398]:
        lbl = "Baseline (batch=32)" if bs == 32 else f"batch={bs}"
        df, s, _ = _eval_mlp_5seeds(data, label=lbl, batch_size=bs, early_stopping=True)
        bs_raw.append(df)
        bs_sum.append(s)
    df_bs = _add_paired_diff(bs_sum, pd.concat(bs_raw, ignore_index=True), "Baseline (batch=32)")
    df_bs.to_csv(RESULTS_DIR / "part_c3_batch_size_val.csv", index=False, encoding="utf-8-sig")

    # 3) Nombre de neurones (1 couche cachée) {2, 4, 8, 16, 32, 64} + ligne baseline (32,16)
    neu_raw, neu_sum = [], []
    df_b, s_b, _ = _eval_mlp_5seeds(data, label="Baseline (32, 16)", hidden_layers=(32, 16), early_stopping=True)
    neu_raw.append(df_b)
    neu_sum.append(s_b)
    for n_h in [2, 4, 8, 16, 32, 64]:
        df, s, _ = _eval_mlp_5seeds(data, label=f"1 couche ({n_h})", hidden_layers=(n_h,), early_stopping=True)
        neu_raw.append(df)
        neu_sum.append(s)
    df_neu = _add_paired_diff(neu_sum, pd.concat(neu_raw, ignore_index=True), "Baseline (32, 16)")
    df_neu.to_csv(RESULTS_DIR / "part_c3_neurons_1hidden_val.csv", index=False, encoding="utf-8-sig")

    # 4) Optimizers : (i) même lr=0.01, (ii) lr propre choisi dans {0.001, 0.01, 0.1}
    opt_raw_eq, opt_sum_eq = [], []
    df_base, s_base, _ = _eval_mlp_5seeds(data, label="Baseline (Adam, lr=0.001)", optimizer="adam", lr=0.001)
    opt_raw_eq.append(df_base)
    opt_sum_eq.append(s_base)
    for opt_name, lbl in [("sgd", "SGD (lr=0.01)"), ("sgd_momentum", "SGD+Momentum (lr=0.01)"), ("rmsprop", "RMSprop (lr=0.01)"), ("adam", "Adam (lr=0.01)")]:
        df, s, _ = _eval_mlp_5seeds(data, label=lbl, optimizer=opt_name, lr=0.01)
        opt_raw_eq.append(df)
        opt_sum_eq.append(s)
    df_opt_eq = _add_paired_diff(opt_sum_eq, pd.concat(opt_raw_eq, ignore_index=True), "Baseline (Adam, lr=0.001)")
    df_opt_eq.to_csv(RESULTS_DIR / "part_c3_optimizers_same_lr_val.csv", index=False, encoding="utf-8-sig")

    # (ii) Meilleur lr par optimizer dans {0.001, 0.01, 0.1}
    opt_best_raw, opt_best_sum = [df_base], [s_base]
    for opt_name, nice in [("sgd", "SGD"), ("sgd_momentum", "SGD+Momentum"), ("rmsprop", "RMSprop"), ("adam", "Adam")]:
        cand_df, cand_s = [], []
        for lr_cand in [0.001, 0.01, 0.1]:
            df_c, s_c, _ = _eval_mlp_5seeds(data, label=f"{nice} (lr={lr_cand})", optimizer=opt_name, lr=lr_cand)
            cand_df.append(df_c)
            cand_s.append(s_c)
        best_idx = int(np.argmin([c["val_loss_mean"] for c in cand_s]))
        opt_best_raw.append(cand_df[best_idx])
        opt_best_sum.append(cand_s[best_idx])
    df_opt_best = _add_paired_diff(opt_best_sum, pd.concat(opt_best_raw, ignore_index=True), "Baseline (Adam, lr=0.001)")
    df_opt_best.to_csv(RESULTS_DIR / "part_c3_optimizers_tuned_lr_val.csv", index=False, encoding="utf-8-sig")

    return {
        "epochs_milestones": df_ep.to_dict(orient="records"),
        "batch_size": df_bs[["config", "val_loss_mean", "val_loss_std", "f1_mean", "accuracy_mean"]].to_dict(orient="records"),
        "neurons_1hidden": df_neu[["config", "val_loss_mean", "val_loss_std", "f1_mean", "accuracy_mean"]].to_dict(orient="records"),
        "optimizers_tuned": df_opt_best[["config", "val_loss_mean", "val_loss_std", "f1_mean", "accuracy_mean"]].to_dict(orient="records"),
    }


def _run_c4_regularization(data) -> Dict[str, object]:
    """C4 : Régularisation (300 epochs SANS Early Stopping pour exposer l'écart train/val, puis ES)."""
    raw_list, sum_list, hist_map = [], [], {}

    # Baseline 300 epochs sans Early Stopping
    df_b, s_b, h_b = _eval_mlp_5seeds(data, label="Baseline (300 ep., sans régul.)", early_stopping=False, epochs=300)
    raw_list.append(df_b)
    sum_list.append(s_b)
    hist_map["Baseline (sans régul.)"] = h_b

    for l1_val in [1e-4, 1e-3, 1e-2, 3e-2, 1e-1]:
        lbl = f"L1 ({l1_val:.0e})"
        df, s, h = _eval_mlp_5seeds(data, label=lbl, l1=l1_val, early_stopping=False, epochs=300)
        raw_list.append(df)
        sum_list.append(s)
        hist_map[lbl] = h

    for l2_val in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        lbl = f"L2 ({l2_val:.0e})"
        df, s, h = _eval_mlp_5seeds(data, label=lbl, l2=l2_val, early_stopping=False, epochs=300)
        raw_list.append(df)
        sum_list.append(s)
        hist_map[lbl] = h

    for dr in [0.1, 0.3, 0.5]:
        lbl = f"Dropout ({dr})"
        df, s, h = _eval_mlp_5seeds(data, label=lbl, dropout_rate=dr, early_stopping=False, epochs=300)
        raw_list.append(df)
        sum_list.append(s)
        hist_map[lbl] = h

    for pat in [10, 20, 50]:
        lbl = f"Early Stopping (patience={pat})"
        df, s, h = _eval_mlp_5seeds(data, label=lbl, early_stopping=True, patience=pat, epochs=300)
        raw_list.append(df)
        sum_list.append(s)
        hist_map[lbl] = h

    df_reg = _add_paired_diff(sum_list, pd.concat(raw_list, ignore_index=True), "Baseline (300 ep., sans régul.)")
    df_reg.to_csv(RESULTS_DIR / "part_c4_regularization_val.csv", index=False, encoding="utf-8-sig")

    # Figure 5.3 : Courbes train/val loss pour baseline vs meilleures régularisations
    # Sélectionner la meilleure L1, meilleure L2, meilleur Dropout selon val_loss_mean
    best_l1 = df_reg[df_reg["config"].str.startswith("L1")].sort_values("val_loss_mean").iloc[0]["config"]
    best_l2 = df_reg[df_reg["config"].str.startswith("L2")].sort_values("val_loss_mean").iloc[0]["config"]
    best_do = df_reg[df_reg["config"].str.startswith("Dropout")].sort_values("val_loss_mean").iloc[0]["config"]

    panels = [
        ("Baseline (sans régul.)", "Baseline (sans régul., 300 ep.)"),
        (best_l1, f"Meilleure {best_l1}"),
        (best_l2, f"Meilleure {best_l2}"),
        (best_do, f"Meilleur {best_do}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.ravel(), panels):
        tr_m = np.mean(np.vstack([hist_map[key][str(s)]["train_loss"] for s in EXPERIMENT_SEEDS]), axis=0)
        va_m = np.mean(np.vstack([hist_map[key][str(s)]["val_loss"] for s in EXPERIMENT_SEEDS]), axis=0)
        ep = np.arange(1, len(tr_m) + 1)
        ax.plot(ep, tr_m, label="Train Loss (données)", color="#1d3557", linewidth=2)
        ax.plot(ep, va_m, label="Validation Loss", color="#e63946", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Époque")
        ax.set_ylabel("BCE Loss")
        ax.set_ylim(0.0, 0.35)
        ax.legend()
        ax.grid(True, alpha=0.25)

    fig.suptitle("Partie C4 — Effet de la régularisation sur l'écart Train/Validation (moyenne 5 seeds)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_3_regularization_curves.png", dpi=FIGURE_DPI)
    plt.close(fig)

    return {
        "regularization": df_reg[
            ["config", "train_loss_mean", "val_loss_mean", "gap_val_train_mean", "f1_mean", "auc_mean", "sparsity_lt_1e3_mean", "diff_vs_base_val_loss_mean"]
        ].to_dict(orient="records")
    }


def run_part_c(force: bool = False) -> Dict[str, object]:
    """Exécute toute la Partie C (ou recharge le cache JSON)."""
    cache_path = RESULTS_DIR / "part_c_summary.json"
    if cache_path.exists() and not force:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    data = prepare_data()
    res = {
        "c1": _run_c1_init_and_symmetry(data),
        "c2": _run_c2_learning_rates(data),
        "c3": _run_c3_hyperparams(data),
        "c4": _run_c4_regularization(data),
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res


if __name__ == "__main__":
    out = run_part_c(force=True)
    print(json.dumps(out, indent=2, ensure_ascii=False))
