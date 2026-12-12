"""Chargement, audit qualité, split stratifié 70/15/15, standardisation et exploration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    FIGURE_DPI,
    FIGURES_DIR,
    RESULTS_DIR,
    SPLIT_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

SPLIT_INDICES_PATH = RESULTS_DIR / "split_indices.npz"

DATASET_METADATA: Dict[str, str] = {
    "nom": "Breast Cancer Wisconsin (Diagnostic)",
    "source": "UCI Machine Learning Repository / scikit-learn (load_breast_cancer)",
    "url_uci": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
    "doi": "10.24432/C5DW2B",
    "auteurs": "Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian (University of Wisconsin, 1995)",
    "date_consultation": "2026-12-11",
    "licence_dataset": "CC BY 4.0 (UCI Machine Learning Repository)",
    "licence_distribution_sklearn": "BSD-3-Clause (distribution scikit-learn)",
    "decision_outliers": (
        "Aucune observation n'est supprimée : les 442 valeurs hors bornes IQR sur le train "
        "correspondent à des mesures cliniques réelles (ex. tumeurs volumineuses ou irrégulières) "
        "porteuses d'information diagnostique ; StandardScaler est conservé pour homogénéiser les échelles."
    ),
    "decision_colinearite": (
        "Les 30 variables sont conservées malgré 15 paires fortement corrélées (|r| >= 0,95, "
        "familles radius/perimeter/area) afin de respecter le périmètre complet du jeu de données, "
        "d'observer l'effet de la régularisation (L1/L2) et d'éviter une sélection ad hoc."
    ),
    "problematique": (
        "Classification binaire supervisée visant à prédire si une masse mammaire est "
        "maligne (y=1) ou bénigne (y=0) à partir de 30 descripteurs morphologiques de noyaux cellulaires."
    ),
    "pertinence_ann_mlp": (
        "Les 30 variables sont numériques continues, présentent des échelles hétérogènes, "
        "une forte colinéarité (rayon/périmètre/aire) et des frontières potentiellement non linéaires, "
        "ce qui en fait un cas adapté pour comparer un ANN linéaire (1 couche) et un MLP non linéaire."
    ),
}

# Significations en français des 10 descripteurs de base (déclinés en mean, error, worst)
BASE_FEATURE_DESCRIPTIONS: Dict[str, Tuple[str, str]] = {
    "radius": (
        "Rayon (distance moyenne du centre aux points du contour)",
        "Variable morphologique centrale fortement liée à la taille tumorale",
    ),
    "texture": (
        "Texture (écart-type des niveaux de gris)",
        "Mesure l'hétérogénéité interne du noyau cellulaire",
    ),
    "perimeter": (
        "Périmètre du contour cellulaire",
        "Fortement corrélé au rayon et à l'aire (redondance géométrique)",
    ),
    "area": (
        "Aire du noyau cellulaire",
        "Fortement corrélée au rayon et au périmètre (croissance quadratique)",
    ),
    "smoothness": (
        "Régularité du contour (variation locale des longueurs de rayon)",
        "Capture les irrégularités fines du contour cellulaire",
    ),
    "compactness": (
        "Compacité (périmètre² / aire - 1,0)",
        "Mesure l'écart du contour par rapport à une forme circulaire",
    ),
    "concavity": (
        "Concavité (sévérité des portions concaves du contour)",
        "Indicateur important des contours irréguliers des tumeurs malignes",
    ),
    "concave points": (
        "Nombre de portions concaves du contour",
        "Souvent très discriminant entre tumeurs bénignes et malignes",
    ),
    "symmetry": (
        "Symétrie du noyau cellulaire",
        "Mesure l'asymétrie morphologique du noyau",
    ),
    "fractal dimension": (
        "Dimension fractale (« approximation du trait de côte » - 1)",
        "Mesure la complexité géométrique du contour",
    ),
}


@dataclass
class PreparedData:
    """Conteneur immuable des données préparées et standardisées sur le train."""

    X_raw: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray
    X_train_raw: np.ndarray
    X_val_raw: np.ndarray
    X_test_raw: np.ndarray
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler


def load_raw_breast_cancer() -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Charge Breast Cancer Wisconsin et recode y = 1 - target (1 = Malin, 0 = Bénin)."""
    bunch = load_breast_cancer()
    X = bunch.data.astype(np.float64)
    # Dans sklearn : 0 = malignant, 1 = benign -> recodage : 1 = Malin (classe positive), 0 = Bénin
    y = (1 - bunch.target).astype(np.int64)
    feature_names = list(bunch.feature_names)
    return X, y, feature_names


def load_or_create_split_indices(
    y: np.ndarray, force_recreate: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crée une seule fois (ou recharge) les indices stratifiés 70/15/15 avec SPLIT_SEED."""
    if SPLIT_INDICES_PATH.exists() and not force_recreate:
        loaded = np.load(SPLIT_INDICES_PATH)
        return loaded["idx_train"], loaded["idx_val"], loaded["idx_test"]

    assert np.isclose(TRAIN_RATIO + VAL_RATIO + TEST_RATIO, 1.0)
    all_idx = np.arange(len(y))
    idx_train, idx_temp = train_test_split(
        all_idx,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=y,
        random_state=SPLIT_SEED,
    )
    val_share_of_temp = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=(1.0 - val_share_of_temp),
        stratify=y[idx_temp],
        random_state=SPLIT_SEED,
    )

    np.savez(SPLIT_INDICES_PATH, idx_train=idx_train, idx_val=idx_val, idx_test=idx_test)
    return idx_train, idx_val, idx_test


def prepare_data(force_recreate_split: bool = False) -> PreparedData:
    """Charge les données, applique le split fixe 70/15/15 et ajuste StandardScaler sur train."""
    X_raw, y, feature_names = load_raw_breast_cancer()
    idx_train, idx_val, idx_test = load_or_create_split_indices(
        y, force_recreate=force_recreate_split
    )

    X_train_raw, y_train = X_raw[idx_train], y[idx_train]
    X_val_raw, y_val = X_raw[idx_val], y[idx_val]
    X_test_raw, y_test = X_raw[idx_test], y[idx_test]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    return PreparedData(
        X_raw=X_raw,
        y=y,
        feature_names=feature_names,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        scaler=scaler,
    )


def audit_data_quality(data: PreparedData) -> Dict[str, object]:
    """Réalise l'audit qualité (NaN, doublons, IQR sur train, effectifs et standardisation)."""
    df_all = pd.DataFrame(data.X_raw, columns=data.feature_names)
    df_train = pd.DataFrame(data.X_train_raw, columns=data.feature_names)

    n_missing = int(df_all.isna().sum().sum())
    n_duplicates = int(df_all.duplicated().sum())

    # Outliers IQR calculés sur le train uniquement
    q1 = df_train.quantile(0.25)
    q3 = df_train.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_counts_train = ((df_train < lower) | (df_train > upper)).sum()

    def _split_stats(y_vec: np.ndarray) -> Dict[str, float]:
        n = int(len(y_vec))
        n_mal = int((y_vec == 1).sum())
        n_ben = int((y_vec == 0).sum())
        return {
            "n_total": n,
            "n_malin": n_mal,
            "n_benin": n_ben,
            "prop_malin": round(n_mal / n, 4),
            "prop_benin": round(n_ben / n, 4),
        }

    # Vérification de standardisation
    train_mean_max_abs = float(np.max(np.abs(data.X_train.mean(axis=0))))
    train_std_max_err = float(np.max(np.abs(data.X_train.std(axis=0, ddof=0) - 1.0)))
    val_mean_max_abs = float(np.max(np.abs(data.X_val.mean(axis=0))))
    val_std_max_err = float(np.max(np.abs(data.X_val.std(axis=0, ddof=0) - 1.0)))
    test_mean_max_abs = float(np.max(np.abs(data.X_test.mean(axis=0))))
    test_std_max_err = float(np.max(np.abs(data.X_test.std(axis=0, ddof=0) - 1.0)))

    summary = {
        "n_observations": int(data.X_raw.shape[0]),
        "n_features": int(data.X_raw.shape[1]),
        "n_missing": n_missing,
        "n_duplicates": n_duplicates,
        "total_iqr_outlier_cells_train": int(outlier_counts_train.sum()),
        "top_outlier_features_train": outlier_counts_train.sort_values(ascending=False)
        .head(5)
        .to_dict(),
        "splits": {
            "global": _split_stats(data.y),
            "train": _split_stats(data.y_train),
            "val": _split_stats(data.y_val),
            "test": _split_stats(data.y_test),
        },
        "standardization_check": {
            "train_max_abs_mean": train_mean_max_abs,
            "train_max_std_err": train_std_max_err,
            "val_max_abs_mean": val_mean_max_abs,
            "val_max_std_err": val_std_max_err,
            "test_max_abs_mean": test_mean_max_abs,
            "test_max_std_err": test_std_max_err,
        },
    }
    return summary


def build_feature_dictionary(data: PreparedData) -> pd.DataFrame:
    """Construit le dictionnaire des 30 features (statistiques calculées sur le TRAIN)."""
    df_train = pd.DataFrame(data.X_train_raw, columns=data.feature_names)
    rows = []

    for feat in data.feature_names:
        if feat.startswith("mean "):
            famille = "Moyenne (mean)"
            base = feat[len("mean ") :]
        elif feat.endswith(" error"):
            famille = "Erreur standard (SE)"
            base = feat[: -len(" error")]
        elif feat.startswith("worst "):
            famille = "Pire valeur (worst)"
            base = feat[len("worst ") :]
        else:
            famille = "Autre"
            base = feat

        desc_base, role_base = BASE_FEATURE_DESCRIPTIONS.get(
            base, (feat, "Descripteur morphologique")
        )
        s = df_train[feat]
        rows.append(
            {
                "Feature": feat,
                "Famille": famille,
                "Signification": f"{desc_base} [{famille}]",
                "Type": "Numérique continue (float64)",
                "Unité": "non spécifiée",
                "Min (Train)": round(float(s.min()), 4),
                "Max (Train)": round(float(s.max()), 4),
                "Moyenne (Train)": round(float(s.mean()), 4),
                "Écart-type (Train)": round(float(s.std(ddof=1)), 4),
                "Rôle et justification": role_base,
            }
        )

    df_dict = pd.DataFrame(rows)
    df_dict.to_csv(RESULTS_DIR / "feature_dictionary_train.csv", index=False, encoding="utf-8-sig")
    return df_dict


def generate_exploratory_figures(data: PreparedData) -> None:
    """Génère les figures exploratoires corrigées (calculées sur le jeu d'entraînement)."""
    df_train = pd.DataFrame(data.X_train_raw, columns=data.feature_names)
    df_train["Diagnostic"] = np.where(data.y_train == 1, "Malin (1)", "Bénin (0)")
    palette = {"Bénin (0)": "#2a9d8f", "Malin (1)": "#e63946"}

    # Figure 1.1 : 4 graphiques exploratoires (corrigés depuis mlp_breast_cancer_reference.py)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1) Scatter plot : mean radius vs mean texture
    ax = axes[0, 0]
    for label, marker, color in [("Bénin (0)", "o", "#2a9d8f"), ("Malin (1)", "x", "#e63946")]:
        sub = df_train[df_train["Diagnostic"] == label]
        ax.scatter(
            sub["mean radius"],
            sub["mean texture"],
            label=label,
            c=color,
            marker=marker,
            alpha=0.75,
            s=32,
        )
    ax.set_title("Rayon moyen vs Texture moyenne (Train)")
    ax.set_xlabel("Rayon moyen (mean radius)")
    ax.set_ylabel("Texture moyenne (mean texture)")
    ax.legend()
    ax.grid(True, alpha=0.25)

    # 2) Boxplot : mean perimeter par diagnostic
    ax = axes[0, 1]
    sns.boxplot(
        data=df_train,
        x="Diagnostic",
        y="mean perimeter",
        hue="Diagnostic",
        palette=palette,
        legend=False,
        ax=ax,
    )
    ax.set_title("Distribution du périmètre moyen selon le diagnostic (Train)")
    ax.set_xlabel("Diagnostic")
    ax.set_ylabel("Périmètre moyen (mean perimeter)")
    ax.grid(True, axis="y", alpha=0.25)

    # 3) Histogramme : mean smoothness
    ax = axes[1, 0]
    ax.hist(
        [
            df_train.loc[df_train["Diagnostic"] == "Bénin (0)", "mean smoothness"],
            df_train.loc[df_train["Diagnostic"] == "Malin (1)", "mean smoothness"],
        ],
        bins=16,
        color=["#2a9d8f", "#e63946"],
        label=["Bénin (0)", "Malin (1)"],
        alpha=0.75,
    )
    ax.set_title("Histogramme de la régularité moyenne (Train)")
    ax.set_xlabel("Régularité moyenne (mean smoothness)")
    ax.set_ylabel("Effectif")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)

    # 4) Violin plot : mean compactness
    ax = axes[1, 1]
    sns.violinplot(
        data=df_train,
        x="Diagnostic",
        y="mean compactness",
        hue="Diagnostic",
        palette=palette,
        legend=False,
        ax=ax,
    )
    ax.set_title("Violin plot de la compacité moyenne par diagnostic (Train)")
    ax.set_xlabel("Diagnostic")
    ax.set_ylabel("Compacité moyenne (mean compactness)")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Exploration visuelle corrigée — Jeu d'entraînement (n = 398)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_1_exploration_features.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # Figure 1.2 : Heatmap de corrélation (calculée uniquement sur le Train)
    corr = df_train[data.feature_names].corr()
    fig, ax = plt.subplots(figsize=(14, 11.5))
    sns.heatmap(
        corr,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8, "label": "Corrélation de Pearson"},
        ax=ax,
    )
    ax.set_title(
        "Matrice de corrélation des 30 variables — Jeu d'entraînement uniquement (n = 398)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_2_correlation_heatmap.png", dpi=FIGURE_DPI)
    plt.close(fig)

    # Figure 1.3 : Répartition des classes dans Train / Val / Test
    split_labels = ["Train (70 %)", "Validation (15 %)", "Test (15 %)"]
    y_lists = [data.y_train, data.y_val, data.y_test]
    benin_counts = [int((yv == 0).sum()) for yv in y_lists]
    malin_counts = [int((yv == 1).sum()) for yv in y_lists]

    x_pos = np.arange(len(split_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 5))
    b1 = ax.bar(x_pos - width / 2, benin_counts, width, label="Bénin (y = 0)", color="#2a9d8f")
    b2 = ax.bar(x_pos + width / 2, malin_counts, width, label="Malin (y = 1)", color="#e63946")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(split_labels)
    ax.set_ylabel("Nombre d'observations")
    ax.set_title("Répartition stratifiée des classes par ensemble (SPLIT_SEED = 42)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_3_class_distribution_splits.png", dpi=FIGURE_DPI)
    plt.close(fig)


def run_phase1() -> Dict[str, object]:
    """Exécute toute la Phase 1 et sauvegarde les artefacts dans results/ et figures/."""
    data = prepare_data()
    audit = audit_data_quality(data)
    df_dict = build_feature_dictionary(data)
    generate_exploratory_figures(data)

    # Sauvegarde du bilan qualité en JSON et des effectifs en CSV
    with open(RESULTS_DIR / "phase1_data_audit.json", "w", encoding="utf-8") as f:
        json.dump(
            {"metadata": DATASET_METADATA, "audit": audit},
            f,
            indent=2,
            ensure_ascii=False,
        )

    split_df = pd.DataFrame.from_dict(audit["splits"], orient="index")
    split_df.index.name = "Ensemble"
    split_df.to_csv(RESULTS_DIR / "split_summary.csv", encoding="utf-8-sig")

    # Top paires corrélées sur train (|r| > 0.95) pour documentation
    df_train = pd.DataFrame(data.X_train_raw, columns=data.feature_names)
    corr = df_train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr = [
        {"feature_1": col, "feature_2": row, "abs_corr": round(float(upper.loc[row, col]), 4)}
        for col in upper.columns
        for row in upper.index
        if pd.notna(upper.loc[row, col]) and upper.loc[row, col] >= 0.95
    ]
    pd.DataFrame(high_corr).sort_values("abs_corr", ascending=False).to_csv(
        RESULTS_DIR / "high_correlations_train.csv", index=False, encoding="utf-8-sig"
    )

    return {
        "audit": audit,
        "n_dict_rows": len(df_dict),
        "n_high_corr_pairs": len(high_corr),
    }


if __name__ == "__main__":
    res = run_phase1()
    print(json.dumps(res, indent=2, ensure_ascii=False))
