"""Phase 8 — Partie F : Sélection du seuil sur Validation, garde-fou SHA-256 et évaluation unique."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.ann import SingleLayerANN
from src.config import (
    EXPERIMENT_SEEDS,
    FIGURE_DPI,
    FIGURES_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
)
from src.data import PreparedData, prepare_data
from src.metrics import compute_binary_metrics
from src.mlp import MLP

SCRIPT_VERSION = "1.0.0"
DECL_PATH = RESULTS_DIR / "test_protocol_declaration.json"
DECL_SHA_PATH = RESULTS_DIR / "test_protocol_declaration.sha256"
ACCESS_LOG_PATH = RESULTS_DIR / "test_access_log.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_test_guard(
    allow_rerun: bool = False,
    decl_path: Path = DECL_PATH,
    decl_sha_path: Path = DECL_SHA_PATH,
    access_log_path: Path = ACCESS_LOG_PATH,
    project_root: Path = PROJECT_ROOT,
) -> str:
    """Vérifie l'intégrité du protocole gelé et empêche toute ré-exécution non autorisée."""
    if not decl_path.exists():
        raise RuntimeError(f"Déclaration introuvable : {decl_path}")
    if not decl_sha_path.exists():
        raise RuntimeError(f"Empreinte SHA-256 attendue introuvable : {decl_sha_path}")

    actual_decl_sha = _sha256_file(decl_path)
    expected_decl_sha = decl_sha_path.read_text(encoding="utf-8").strip()
    if actual_decl_sha != expected_decl_sha:
        raise RuntimeError(
            f"Garde-fou déclenché : hash de {decl_path.name} modifié "
            f"(attendu {expected_decl_sha}, observé {actual_decl_sha})."
        )

    decl = json.loads(decl_path.read_text(encoding="utf-8"))
    for rel_path, expected_hash in decl.get("file_sha256", {}).items():
        target = project_root / rel_path
        if not target.exists():
            raise RuntimeError(f"Garde-fou déclenché : fichier manquant {rel_path}.")
        actual_hash = _sha256_file(target)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Garde-fou déclenché : {rel_path} modifié "
                f"(attendu {expected_hash}, observé {actual_hash})."
            )

    if access_log_path.exists() and not allow_rerun:
        raise RuntimeError(
            f"Garde-fou déclenché : {access_log_path.name} existe déjà. "
            "Une deuxième exécution sur le test est refusée sans --allow-rerun."
        )

    return actual_decl_sha


def _f2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    denom = 4.0 * prec + rec
    return (5.0 * prec * rec / denom) if denom > 0 else 0.0


def select_threshold_f2_on_val(y_val: np.ndarray, proba_val: np.ndarray) -> float:
    """Choisit τ* sur la VALIDATION en maximisant F2 parmi les milieux des probabilités distinctes."""
    uniq = np.unique(np.sort(proba_val))
    if len(uniq) <= 1:
        return 0.5
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    best_f2 = -1.0
    best_thrs: List[float] = []
    for thr in mids:
        score = _f2_score(y_val, (proba_val >= thr).astype(np.int64))
        if score > best_f2 + 1e-12:
            best_f2 = score
            best_thrs = [float(thr)]
        elif abs(score - best_f2) <= 1e-12:
            best_thrs.append(float(thr))
    return min(best_thrs, key=lambda t: abs(t - 0.5))


def _exact_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, object]:
    """Test de McNemar exact bilatéral basé sur les discordances (n01, n10)."""
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    n10 = int(np.sum(ok_a & ~ok_b))  # A juste, B faux
    n01 = int(np.sum(~ok_a & ok_b))  # A faux, B juste
    n = n10 + n01
    if n == 0:
        p_val = 1.0
    else:
        k_min = min(n10, n01)
        tail = sum(math.comb(n, k) for k in range(k_min + 1)) * (0.5 ** n)
        p_val = min(1.0, 2.0 * tail)
    return {"n_ann_ok_mlp_err": n10, "n_ann_err_mlp_ok": n01, "p_value_exact": float(p_val)}


def _bootstrap_ci(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Calcule les intervalles de confiance à 95 % par bootstrap percentile."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ["accuracy", "precision", "recall", "specificity", "f1", "auc", "brier_score"]
    samples: Dict[str, List[float]] = {k: [] for k in keys}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = proba[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = compute_binary_metrics(yt, yp, threshold=threshold)
        for k in keys:
            samples[k].append(float(m[k]))
    return {
        k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        for k, v in samples.items()
        if len(v) > 0
    }


def _train_declared_models(
    data: PreparedData,
    seed: int,
) -> Tuple[SingleLayerANN, MLP]:
    ann = SingleLayerANN(
        n_features=data.X_train.shape[1],
        lr=0.5,
        epochs=300,
        batch_size=None,
        init_method="xavier",
        seed=seed,
    )
    ann.fit(data.X_train, data.y_train, data.X_val, data.y_val)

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
        seed=seed,
    )
    mlp.fit(data.X_train, data.y_train, data.X_val, data.y_val)
    return ann, mlp


def run_part_f(
    split: str = "val",
    allow_rerun: bool = False,
    data_loader: Callable[[], PreparedData] = prepare_data,
) -> Dict[str, object]:
    """Exécute l'évaluation finale (mode 'test' protégé par garde-fou, ou 'val' pour débogage)."""
    if split not in ("val", "test"):
        raise ValueError("split doit être 'val' ou 'test'.")

    decl_sha = None
    if split == "test":
        decl_sha = verify_test_guard(allow_rerun=allow_rerun)
        log_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "declaration_sha256": decl_sha,
            "script_version": SCRIPT_VERSION,
            "split": "test",
            "allow_rerun": bool(allow_rerun),
        }
        ACCESS_LOG_PATH.write_text(
            json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    data = data_loader()
    X_eval = data.X_val if split == "val" else data.X_test
    X_eval_raw = data.X_val_raw if split == "val" else data.X_test_raw
    y_eval = data.y_val if split == "val" else data.y_test

    rows: List[Dict[str, object]] = []
    probas_by_model: Dict[str, Dict[int, np.ndarray]] = {"ann_1layer": {}, "mlp_32": {}}
    thresholds_by_model: Dict[str, Dict[int, float]] = {"ann_1layer": {}, "mlp_32": {}}

    for seed in EXPERIMENT_SEEDS:
        ann, mlp = _train_declared_models(data, seed)
        for model_id, model in [("ann_1layer", ann), ("mlp_32", mlp)]:
            p_val = model.predict_proba(data.X_val)
            tau_star = select_threshold_f2_on_val(data.y_val, p_val)
            p_eval = model.predict_proba(X_eval)
            probas_by_model[model_id][seed] = p_eval
            thresholds_by_model[model_id][seed] = tau_star

            loss_eval = (
                model.compute_cost(X_eval, y_eval)
                if isinstance(model, SingleLayerANN)
                else model.compute_losses(X_eval, y_eval)[0]
            )

            for thr_label, thr_val in [("seuil_F2_val", tau_star), ("seuil_0.5", 0.5)]:
                m = compute_binary_metrics(y_eval, p_eval, threshold=thr_val)
                f2_val = _f2_score(y_eval, (p_eval >= thr_val).astype(np.int64))
                rows.append(
                    {
                        "split": split,
                        "model": model_id,
                        "seed": seed,
                        "threshold_type": thr_label,
                        "threshold": thr_val,
                        "bce_loss": loss_eval,
                        "f2": f2_val,
                        **m,
                    }
                )

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(RESULTS_DIR / f"part_f_{split}_5seeds_raw.csv", index=False, encoding="utf-8-sig")

    metric_cols = [
        "threshold", "bce_loss", "accuracy", "precision", "recall", "specificity",
        "f1", "f2", "error_rate", "auc", "average_precision", "brier_score",
    ]
    sum_rows = []
    for model_id in ["ann_1layer", "mlp_32"]:
        for thr_label in ["seuil_F2_val", "seuil_0.5"]:
            sub = df_raw[(df_raw["model"] == model_id) & (df_raw["threshold_type"] == thr_label)]
            r: Dict[str, object] = {"model": model_id, "threshold_type": thr_label}
            for c in metric_cols:
                r[f"{c}_mean"] = float(sub[c].mean())
                r[f"{c}_std"] = float(sub[c].std(ddof=1))
            sum_rows.append(r)
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(RESULTS_DIR / f"part_f_{split}_summary.csv", index=False, encoding="utf-8-sig")

    # Bootstrap 95% CI et McNemar pour la seed représentative (42)
    p_ann_42 = probas_by_model["ann_1layer"][42]
    p_mlp_42 = probas_by_model["mlp_32"][42]
    tau_ann_42 = thresholds_by_model["ann_1layer"][42]
    tau_mlp_42 = thresholds_by_model["mlp_32"][42]

    bootstrap_ci = {
        "ann_seuil_F2": _bootstrap_ci(y_eval, p_ann_42, tau_ann_42),
        "ann_seuil_0.5": _bootstrap_ci(y_eval, p_ann_42, 0.5),
        "mlp_seuil_F2": _bootstrap_ci(y_eval, p_mlp_42, tau_mlp_42),
        "mlp_seuil_0.5": _bootstrap_ci(y_eval, p_mlp_42, 0.5),
    }
    mcnemar = {
        "at_seuil_F2": _exact_mcnemar(
            y_eval, (p_ann_42 >= tau_ann_42).astype(int), (p_mlp_42 >= tau_mlp_42).astype(int)
        ),
        "at_seuil_0.5": _exact_mcnemar(
            y_eval, (p_ann_42 >= 0.5).astype(int), (p_mlp_42 >= 0.5).astype(int)
        ),
    }

    # Liste des FP / FN (seed 42, MLP principal et ANN)
    key_feats = ["mean radius", "mean texture", "mean perimeter", "mean area", "worst concave points"]
    feat_idx = [data.feature_names.index(fn) for fn in key_feats]
    err_rows = []
    for model_id, probs, tau in [
        ("ann_1layer", p_ann_42, tau_ann_42),
        ("mlp_32", p_mlp_42, tau_mlp_42),
    ]:
        for thr_lbl, thr in [("seuil_F2", tau), ("seuil_0.5", 0.5)]:
            pred = (probs >= thr).astype(int)
            for i in np.where(pred != y_eval)[0]:
                err_type = "FP" if (pred[i] == 1 and y_eval[i] == 0) else "FN"
                row_e: Dict[str, object] = {
                    "model": model_id,
                    "threshold_type": thr_lbl,
                    "threshold": round(thr, 4),
                    "eval_index": int(i),
                    "y_true": int(y_eval[i]),
                    "y_pred": int(pred[i]),
                    "error_type": err_type,
                    "proba_malin": round(float(probs[i]), 4),
                }
                for fn, fi in zip(key_feats, feat_idx):
                    row_e[fn] = round(float(X_eval_raw[i, fi]), 4)
                err_rows.append(row_e)
    pd.DataFrame(err_rows).to_csv(RESULTS_DIR / f"part_f_{split}_errors_seed42.csv", index=False, encoding="utf-8-sig")

    # Figures (seed 42 en trait plein, autres seeds en transparence)
    _plot_confusion_matrices(y_eval, p_ann_42, tau_ann_42, p_mlp_42, tau_mlp_42, split)
    _plot_roc_and_pr(y_eval, probas_by_model, split)
    _plot_calibration_and_probs(y_eval, p_ann_42, p_mlp_42, tau_mlp_42, split)

    # Tableau descriptif des 5 activations (seuil 0.5 uniquement, non utilisé pour le choix)
    act_rows = []
    for act_lbl, act_key, alpha in [
        ("Sigmoid", "sigmoid", None),
        ("Tanh", "tanh", None),
        ("ReLU", "relu", None),
        ("Leaky ReLU (α=0,01)", "leaky_relu", 0.01),
        ("ELU (α=1,0)", "elu", 1.0),
    ]:
        for seed in EXPERIMENT_SEEDS:
            m = MLP(
                n_features=data.X_train.shape[1],
                hidden_layers=(32, 16),
                activation=act_key,
                activation_alpha=alpha,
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
            m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            pr = m.predict_proba(X_eval)
            loss_e, _ = m.compute_losses(X_eval, y_eval)
            met = compute_binary_metrics(y_eval, pr, threshold=0.5)
            act_rows.append({"activation": act_lbl, "seed": seed, "bce_loss": loss_e, **met})

    df_act = pd.DataFrame(act_rows).groupby("activation", as_index=False).agg(
        loss_mean=("bce_loss", "mean"),
        loss_std=("bce_loss", "std"),
        acc_mean=("accuracy", "mean"),
        f1_mean=("f1", "mean"),
        recall_mean=("recall", "mean"),
        auc_mean=("auc", "mean"),
    )
    df_act["note"] = "produit après la sélection, non utilisé pour le choix (seuil 0.5)"
    df_act.to_csv(RESULTS_DIR / f"part_f_{split}_appendix_5activations.csv", index=False, encoding="utf-8-sig")

    summary_out = {
        "split": split,
        "declaration_sha256": decl_sha,
        "summary": df_sum.to_dict(orient="records"),
        "bootstrap_ci_seed42": bootstrap_ci,
        "mcnemar_seed42": mcnemar,
        "errors_seed42": err_rows,
        "appendix_5activations": df_act.to_dict(orient="records"),
    }
    (RESULTS_DIR / f"part_f_{split}_report.json").write_text(
        json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary_out


def _plot_confusion_matrices(
    y_eval: np.ndarray,
    p_ann: np.ndarray,
    tau_ann: float,
    p_mlp: np.ndarray,
    tau_mlp: float,
    split: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9))
    specs = [
        (axes[0, 0], p_ann, 0.5, "ANN 0 couche — Seuil 0,5"),
        (axes[0, 1], p_ann, tau_ann, f"ANN 0 couche — Seuil F2 (τ*={tau_ann:.3f})"),
        (axes[1, 0], p_mlp, 0.5, "MLP (32) — Seuil 0,5"),
        (axes[1, 1], p_mlp, tau_mlp, f"MLP (32) — Seuil F2 (τ*={tau_mlp:.3f})"),
    ]
    labels = ["Bénin (0)", "Malin (1)"]
    for ax, probs, thr, title in specs:
        cm = confusion_matrix(y_eval, (probs >= thr).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center", color="white" if val > cm.max() / 2 else "black", fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title(title)

    fig.suptitle(f"Matrices de confusion ({split.upper()}, seed=42)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig8_1_confusion_matrices_{split}.png", dpi=FIGURE_DPI)
    plt.close(fig)


def _plot_roc_and_pr(
    y_eval: np.ndarray,
    probas_by_model: Dict[str, Dict[int, np.ndarray]],
    split: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = {"ann_1layer": "#1d3557", "mlp_32": "#e63946"}
    names = {"ann_1layer": "ANN 0 couche", "mlp_32": "MLP (32)"}

    for model_id in ["ann_1layer", "mlp_32"]:
        for seed in EXPERIMENT_SEEDS:
            pr = probas_by_model[model_id][seed]
            fpr, tpr, _ = roc_curve(y_eval, pr)
            roc_val = auc(fpr, tpr)
            prec, rec, _ = precision_recall_curve(y_eval, pr)
            ap_val = average_precision_score(y_eval, pr)
            is_42 = seed == 42
            axes[0].plot(
                fpr, tpr, color=colors[model_id], alpha=1.0 if is_42 else 0.2,
                linewidth=2.2 if is_42 else 1.0,
                label=f"{names[model_id]} (seed 42, AUC={roc_val:.3f})" if is_42 else None,
            )
            axes[1].plot(
                rec, prec, color=colors[model_id], alpha=1.0 if is_42 else 0.2,
                linewidth=2.2 if is_42 else 1.0,
                label=f"{names[model_id]} (seed 42, AP={ap_val:.3f})" if is_42 else None,
            )

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Aléatoire (AUC=0,5)")
    axes[0].set_title(f"Courbe ROC ({split.upper()})")
    axes[0].set_xlabel("Taux de faux positifs (FPR)")
    axes[0].set_ylabel("Taux de vrais positifs (TPR / Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.25)

    prev = float(np.mean(y_eval))
    axes[1].axhline(prev, color="gray", linestyle="--", linewidth=1.1, label=f"Prévalence ({prev:.3f})")
    axes[1].set_title(f"Courbe Precision–Recall ({split.upper()})")
    axes[1].set_xlabel("Recall (Sensibilité)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig8_2_roc_and_pr_{split}.png", dpi=FIGURE_DPI)
    plt.close(fig)


def _plot_calibration_and_probs(
    y_eval: np.ndarray,
    p_ann: np.ndarray,
    p_mlp: np.ndarray,
    tau_mlp: float,
    split: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for probs, lbl, col in [
        (p_ann, f"ANN 0 couche (Brier={brier_score_loss(y_eval, p_ann):.4f})", "#1d3557"),
        (p_mlp, f"MLP (32) (Brier={brier_score_loss(y_eval, p_mlp):.4f})", "#e63946"),
    ]:
        prob_true, prob_pred = calibration_curve(y_eval, probs, n_bins=5, strategy="quantile")
        axes[0].plot(prob_pred, prob_true, "o-", color=col, linewidth=2, label=lbl)

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Calibration parfaite")
    axes[0].set_title(f"Calibration (5 quantiles, n={len(y_eval)} : prudence)")
    axes[0].set_xlabel("Probabilité prédite moyenne")
    axes[0].set_ylabel("Fraction observée de Malin")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].hist(p_mlp[y_eval == 0], bins=15, alpha=0.7, color="#2a9d8f", label="Bénin réel (0)")
    axes[1].hist(p_mlp[y_eval == 1], bins=15, alpha=0.7, color="#e63946", label="Malin réel (1)")
    axes[1].axvline(0.5, color="black", linestyle="--", label="Seuil 0,5")
    axes[1].axvline(tau_mlp, color="#1d3557", linestyle=":", linewidth=2, label=f"Seuil F2 ({tau_mlp:.3f})")
    axes[1].set_title(f"Probabilités prédites MLP (32) ({split.upper()}, seed=42)")
    axes[1].set_xlabel("P(Malin | x)")
    axes[1].set_ylabel("Effectif")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fig8_3_calibration_and_probs_{split}.png", dpi=FIGURE_DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Partie F — Évaluation finale.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--allow-rerun", action="store_true")
    args = parser.parse_args()
    res = run_part_f(split=args.split, allow_rerun=args.allow_rerun)
    print(json.dumps({"split": res["split"], "declaration_sha256": res["declaration_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
