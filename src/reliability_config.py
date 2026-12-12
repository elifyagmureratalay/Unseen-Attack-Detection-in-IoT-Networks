"""
Configuration for the extended IDS reliability monitoring experiments.

All experimental parameters must be fixed before test evaluation.
"""

from src.config import ROOT_DIR, RANDOM_SEED


# ============================================================
# EXPERIMENT SCOPE
# ============================================================

HELD_OUT_FAMILIES = [
    "Mirai",
    "Recon",
    "Web",
]

MODEL_NAMES = [
    "RandomForest",
    "XGBoost",
    "IsolationForest",
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

PRIMARY_SEED = RANDOM_SEED

RANDOM_SEEDS = [
    42,
    123,
    2026,
    7,
    99,
]


# ============================================================
# BATCH GENERATION
# ============================================================

BATCH_SIZE = 500

BATCHES_PER_SCENARIO = 16

ATTACK_PREVALENCE_LEVELS = [
    0.00,
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
]


# ============================================================
# REFERENCE DISTRIBUTION
# ============================================================

REFERENCE_SIZE = 10_000

REFERENCE_ATTACK_PREVALENCE = 0.30


# ============================================================
# IDS DECISION THRESHOLDS
# ============================================================

THRESHOLD_METHODS = [
    "max_f1",
    "fpr_5_percent",
]

TARGET_IDS_FPR = 0.05


# ============================================================
# RELIABILITY DEGRADATION
# ============================================================

PRIMARY_DEGRADATION_METRIC = "balanced_accuracy"

DEGRADATION_MARGIN = 0.05

SENSITIVITY_MARGINS = [
    0.02,
    0.05,
    0.10,
]


# ============================================================
# MONITORING METHODS
# ============================================================

MONITORING_METHODS = [
    "legacy_mean_ks",
    "mean_ks",
    "max_ks",
    "weighted_ks",
    "prediction_ks",
    "hybrid",
]

BASELINE_METHODS = [
    "always_warning",
    "never_warning",
]

HYBRID_ALPHA = 0.50

WARNING_QUANTILE = 0.95

TARGET_FALSE_WARNING_RATE = 0.05


# ============================================================
# VALIDATION ROLES
# ============================================================

VALIDATION_ROLE_RATIOS = {
    "ids_threshold": 0.40,
    "reliability_reference": 0.30,
    "monitor_calibration": 0.30,
}


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

RELIABILITY_RESULTS_DIR = (
    ROOT_DIR / "results" / "reliability"
)

RELIABILITY_METRICS_DIR = (
    RELIABILITY_RESULTS_DIR / "metrics"
)

RELIABILITY_FIGURES_DIR = (
    RELIABILITY_RESULTS_DIR / "figures"
)

RELIABILITY_CALIBRATION_DIR = (
    RELIABILITY_RESULTS_DIR / "calibration"
)

RELIABILITY_MODELS_DIR = (
    ROOT_DIR / "models" / "reliability"
)