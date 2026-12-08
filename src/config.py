"""Project-wide paths, constants, and reproducible experiment configuration."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
CLASS_WEIGHTED_MODELS_DIR: Path = MODELS_DIR / "class_weighted"
SMOTE_MODELS_DIR: Path = MODELS_DIR / "smote"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
CHARTS_DIR: Path = RESULTS_DIR / "charts"
LOGO_DIR: Path = PROJECT_ROOT / "Logo"
PROJECT_LOGO_PATH: Path = LOGO_DIR / "Logo.png"
COLLEGE_LOGO_PATH: Path = LOGO_DIR / "collage logo.png"

METRICS_FILE: Path = RESULTS_DIR / "metrics.json"
REGISTRY_FILE: Path = MODELS_DIR / "model_registry.json"
SAMPLES_FILE: Path = RESULTS_DIR / "sample_transactions.json"
BULK_SAMPLE_CSV: Path = RESULTS_DIR / "sample_bulk_test.csv"

# Reproducibility and split ratios (60% Train / 20% Validation / 20% Test)
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
VAL_SIZE: float = 0.20

MODEL_ORDER: list[str] = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree Classifier",
    "random_forest": "Random Forest Classifier",
    "xgboost": "XGBoost Classifier",
}

STRATEGY_DISPLAY_NAMES: dict[str, str] = {
    "class_weighted": "Class-Weighted Learning",
    "smote": "SMOTE Oversampling (Train Only)",
}

# Composite fraud ranking emphasizes PR-AUC, F1-score, and Recall rather than Accuracy.
COMPOSITE_WEIGHTS: dict[str, float] = {
    "pr_auc": 0.50,
    "f1_score": 0.30,
    "recall": 0.20,
}

# Consistent dark-blue & academic research palette
THEME_COLORS: dict[str, str] = {
    "primary": "#0F3D75",
    "secondary": "#1E6091",
    "accent": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "danger": "#DC2626",
    "legit": "#0F3D75",
    "fraud": "#DC2626",
    "slate": "#475569",
    "light_bg": "#F8FAFC",
}

MODEL_COLORS: dict[str, str] = {
    "logistic_regression": "#1D4ED8",
    "decision_tree": "#D97706",
    "random_forest": "#0D9488",
    "xgboost": "#0F3D75",
}


def ensure_directories() -> None:
    """Create output directories for models, results, and charts if missing."""
    for directory in (
        MODELS_DIR,
        CLASS_WEIGHTED_MODELS_DIR,
        SMOTE_MODELS_DIR,
        RESULTS_DIR,
        CHARTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
