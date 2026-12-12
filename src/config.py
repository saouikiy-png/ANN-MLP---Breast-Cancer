"""Configuration centrale, chemins et constantes du protocole expérimental."""

from pathlib import Path

# Répertoires du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"
TESTS_DIR = PROJECT_ROOT / "tests"
REFERENCES_DIR = PROJECT_ROOT / "references"

# Création automatique des répertoires de sortie
for _dir in (FIGURES_DIR, RESULTS_DIR, DELIVERABLES_DIR, TESTS_DIR, REFERENCES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Seeds et protocole de séparation (fixés une seule fois)
SPLIT_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Cinq seeds pour évaluer la robustesse (initialisation, mini-batchs, Dropout)
EXPERIMENT_SEEDS = [0, 1, 2, 42, 123]

# Définition fixe de la convergence :
# Première epoch (indexée à partir de 1) où la validation loss est à moins de 1 % de son minimum.
CONVERGENCE_REL_TOL = 0.01

# Paramètres graphiques
FIGURE_DPI = 200
