# Devoir Individuel Master IDIA — Réseaux de Neurones Artificiels : ANN et MLP

**Étudiante :** Yousra Saouiki  
**Filière :** Master IDIA   
**Professeur encadrant :** Prof. Mostafa EZZIYYANI  
**Année universitaire :** 2026 / 2027  

---

## 1. Objectif du projet

Ce dépôt contient l'ensemble du code source, des tests, des figures, des résultats expérimentaux et des livrables pour l'étude expérimentale des réseaux de neurones artificiels (ANN à une couche et perceptron multicouche — MLP) appliqués au jeu de données *Breast Cancer Wisconsin (Diagnostic)*.

Le projet implémente **from scratch en NumPy** l'ANN à une couche et le MLP (propagation avant, rétropropagation, fonctions d'activation et dérivées, initialisations, optimiseurs, régularisation et *Early Stopping*), sans recourir à PyTorch ni TensorFlow.

---

## 2. Justification des choix techniques et dépendances

Conformément aux consignes :
- **NumPy (`2.4.2`)** : implémentation complète *from scratch* de l'ANN et du MLP pour maîtriser et vérifier chaque étape mathématique (calcul matriciel, gradients, stabilité numérique de la perte BCE sur logits).
- **scikit-learn (`1.8.0`)** : chargement du jeu de données (`load_breast_cancer`), découpage stratifié (`train_test_split`), standardisation (`StandardScaler`), réduction de dimension pour la visualisation 2D (`PCA`), calcul des métriques (`roc_auc_score`, `average_precision_score`, `brier_score_loss`, `calibration_curve`, etc.) et validation croisée avec `MLPClassifier`.
- **Pandas (`3.0.1`)** : exploration, statistiques descriptives, dictionnaire des variables et export des tableaux en CSV.
- **Matplotlib (`3.10.8`) & Seaborn (`0.13.2`)** : production de toutes les figures scientifiques (PNG à 200 DPI dans `figures/`).
- **python-docx (`1.2.0`) & python-pptx (`1.0.2`)** : génération automatisée des livrables Word (`.docx`) et PowerPoint (`.pptx`).
- **pytest (`9.2.0`) & ipykernel (`7.2.0`)** : exécution des tests unitaires/validation numérique et exécution reproductible du notebook Jupyter (`notebook.ipynb`, avec `nbformat==5.10.4` et `nbclient==0.10.4` pour l'exécution en ligne de commande).

---

## 3. Structure du projet

```text
ANN MLP/
├── src/                    # Code source modulaire (source de vérité)
│   ├── __init__.py
│   └── config.py           # Constantes, seeds, chemins et protocole expérimental
├── tests/                  # Tests unitaires, gradient check et cohérence notebook/scripts
├── figures/                # Figures PNG (200 DPI) générées par les expériences réelles
├── results/                # Tableaux de résultats exportés en CSV
├── deliverables/           # Rapport (.docx, .pdf), présentation (.pptx), preparation_defense.md
├── notebook.ipynb          # Notebook principal appelant les modules src/
├── requirements.txt        # Versions exactes des dépendances
└── README.md               # Documentation du projet
```

---

## 4. Reproductibilité et Seeds

- **Découpage des données (`SPLIT_SEED = 42`)** : séparation stratifiée fixe **70 % train / 15 % validation / 15 % test**. Le jeu de test n'est jamais utilisé lors des phases d'exploration, de réglage ou de sélection.
- **Seeds d'entraînement (`EXPERIMENT_SEEDS = [0, 1, 2, 42, 123]`)** : font varier uniquement l'initialisation des poids et les tirages aléatoires de l'entraînement (ordre des mini-batchs, masques de Dropout) via `np.random.default_rng(seed)`.

---

## 5. Installation et exécution

### Environnement Python
- **Version testée :** `Python 3.14.3` (autres versions non testées).
- [requirements-flex.txt](requirements-flex.txt) est fourni avec des bornes inférieures (`>=`) pour faciliter l'installation sur d'autres environnements, mais **seuls les résultats de `results/` produits sous Python 3.14.3 font foi**.

### Démarrage rapide (3 commandes)

```powershell
# 1. Installer les dépendances (Python 3.14.3)
pip install -r requirements.txt

# 2. Exécuter la suite de tests (moteur NumPy, garde-fou SHA-256, cohérence défense) — ~6 s
python -m pytest tests/ -v

# 3. Exécuter le notebook reproductible (mode FULL=False : ~21 s ; mode FULL=True : ~2 min 20 s)
python -m src.build_notebook
```

### Modes et temps d'exécution mesurés
- **Notebook en mode réduit (`FULL = False`)** : `~1 s` en noyau (`~21 s` avec démarrage du noyau). Recalcule `seed = 42` pour Données, Gradient check, Parties A, B, C (symétrie), D, E et charge les tableaux 5-seeds et test depuis `results/`.
- **Pipeline complet 5 seeds (`FULL = True`, Parties A à E)** : `~2 min 20 s` au total (Partie A : `~0,2 s`, Partie B : `~14 s`, Partie C incluant toutes les grilles C1–C4 : `~89 s`, Partie D : `~18 s`, Partie E : `~17 s`). Couvre toutes les expériences sur les 5 seeds `[0, 1, 2, 42, 123]` (hors test).

# Exécution de la Phase 1 (Données) et Phase 2 (Tests moteur NumPy)
python -m src.data
python -m pytest tests/ -v

# Exécution de la Phase 3 (Partie A : ANN à une couche)
python -m src.exp_part_a

# Exécution de la Phase 4 (Partie B : 5 fonctions d'activation)
python -m src.exp_part_b

# Exécution de la Phase 5 (Partie C : initialisations, symétrie, LR, hyperparamètres, régularisation)
python -m src.exp_part_c

# Exécution de la Phase 6 (Partie D : MLP, architectures, non-linéarité, XOR, PCA 2D)
python -m src.exp_part_d

# Exécution de la Phase 7 (Partie E : régimes, learning curve et gel du protocole de test)
python -m src.exp_part_e

# Exécution UNIQUE de la Phase 8 (Partie F : évaluation finale sur le test, protégée par garde-fou SHA-256)
python -m src.exp_part_f --split test

# Exécution reproductible du notebook (mode réduit FULL=False : ~0,94 s en noyau, ~23 s avec démarrage du noyau)
python -m src.build_notebook
```

> **Mise en garde méthodologique (sélection sur validation)** : avec de nombreuses configurations évaluées sur `85` observations de validation, la meilleure configuration sur validation est mécaniquement biaisée à la hausse (*winner's curse*). Seule l'évaluation **unique** sur le jeu de test (`n = 86`) en Phase 8 corrige ce biais.
>
> **Notes d'interprétation (Parties C, D, E)** :
> - *Optimizers (Partie C)* : `SGD` sans momentum (`158,4` ep. à `lr=0,01`) et `SGD+Momentum (0,9)` (`34,6` ep. à `lr=0,01`) atteignent une `val_loss` comparable (~`0,091`) mais le momentum accélère nettement la convergence.
> - *Sous-apprentissage (Partie E)* : le scénario `(2 neurones, 10 epochs)` fait varier deux facteurs simultanément (capacité et budget d'epochs).
> - *Loss vs Accuracy (Partie E)* : l'écart d'accuracy entre le meilleur epoch (`0,9882`) et l'epoch 300 (`0,9647`) correspond à exactement `2` échantillons sur `85`, tandis que la `val_loss` triple (`0,0724` → `0,2435`) par excès de confiance.
> - *Initialisation à 3 couches (Partie D6)* : la reprise de l'apprentissage avec `N(0, 0.01²)` malgré l'atténuation initiale des activations dépend de l'optimiseur (`Adam` normalise les gradients) et ne constitue pas une règle générale.
- *Historique des corrections* : une coquille typographique (`1 553` au lieu de `1 537` paramètres pour l'architecture `30→32→16→1`) présente dans un bilan intermédiaire a été détectée par `src/verify_report.py` et corrigée partout.

---

## 6. Partie A — ANN à une couche (résumé)

- **Architecture** : `30 -> 1` (sigmoïde), `W` de forme `(1, 30)`, `b` de forme `(1, 1)`, soit **31 paramètres**.
- **Protocole** : perte BCE calculée sur logits (`bce_with_logits`), initialisation Xavier, sélection sur **validation uniquement** (`lr = 0.5`, *full-batch*, `300` epochs), puis évaluation de robustesse sur les 5 seeds (`[0, 1, 2, 42, 123]`).
- **Artefacts produits** : `results/part_a_*.csv`, `results/part_a_histories.json`, `figures/fig3_1_ann_loss_curves.png`, `figures/fig3_2_ann_top_weights.png`, `figures/fig3_3_ann_minibatch_vs_fullbatch.png`.
- **Jeu de test** : strictement non consulté ; il ne sera utilisé qu'en Phase 8 sur la liste de modèles déclarée à l'avance (ANN une couche de référence + MLP retenu).

---

## 7. Partie B — Comparaison des 5 fonctions d'activation (résumé)

- **Architecture fixe** : `30 -> 32 -> 16 -> 1` (`1 537` paramètres), Adam (`lr = 0.001`), `batch_size = 32`, max `300` epochs, Early Stopping sur `val_loss` (`patience = 20`, restauration des meilleurs poids).
- **Comparaison principale** : initialisation unique **He normale** pour les 5 activations (Sigmoid, Tanh, ReLU, Leaky ReLU `α=0.01`, ELU `α=1.0`) sur 5 seeds.
- **Comparaison complémentaire** : initialisation adaptée (Xavier pour Sigmoid/Tanh, He pour ReLU/Leaky ReLU/ELU).
- **Artefacts produits** : `results/part_b_*.csv`, `results/part_b_histories_he.json`, `figures/fig4_1_activations_and_derivatives.png`, `figures/fig4_2_part_b_val_loss_curves.png`, `figures/fig4_3_part_b_val_loss_f1_summary.png`.

