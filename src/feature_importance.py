"""
Model-specific feature importance for weighted KS monitoring.

Importance values are calculated exclusively from
trained models and permitted calibration data.
"""

from collections.abc import Iterable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier

from src.reliability_config import PRIMARY_SEED
from src.train_models import ModelArtifact, get_attack_scores


def normalize_importance(importances: ArrayLike) -> NDArray[np.float64]:
    """Clip negatives to zero and assign uniform weights if all are zero."""

    values = np.asarray(
        importances,
        dtype=float,
    )

    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Invalid importance vector.")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite feature importance.")

    values = np.maximum(values, 0.0)

    total = values.sum()

    if total == 0:

        return np.full(
            len(values),
            1.0 / len(values),
        )

    return values / total


# ============================================================
# RANDOM FOREST
# ============================================================

def random_forest_importance(
    model: RandomForestClassifier,
) -> NDArray[np.float64]:
    """Return the fitted forest's impurity importances in training order."""

    return np.asarray(
        model.feature_importances_,
        dtype=float,
    )


# ============================================================
# XGBOOST
# ============================================================

def xgboost_importance(
    model: XGBClassifier,
    features: Iterable[str],
) -> NDArray[np.float64]:
    """Read gain by name or position, assigning zero to unused features."""

    booster = model.get_booster()

    importance = booster.get_score(
        importance_type="gain"
    )

    values = []

    for i, feature in enumerate(features):

        value = importance.get(
            feature,
            importance.get(f"f{i}", 0.0),
        )

        values.append(value)

    return np.asarray(values, dtype=float)


# ============================================================
# ISOLATION FOREST
# ============================================================

def isolation_forest_importance(
    model: IsolationForest,
    calibration: pd.DataFrame,
    features: list[str],
    seed: int = PRIMARY_SEED,
    n_repeats: int = 5,
    max_samples: int = 3000,
) -> NDArray[np.float64]:
    """Measure mean absolute score changes after permuting benign features."""

    benign = calibration[
        calibration["label"] == 0
    ]

    if len(benign) == 0:
        raise ValueError("No benign calibration samples.")

    X = benign[features].sample(
        n=min(max_samples, len(benign)),
        random_state=seed,
    ).reset_index(drop=True)

    rng = np.random.default_rng(seed)

    baseline_scores = get_attack_scores(
        "IsolationForest",
        model,
        X,
    )

    importances = []

    for feature in features:

        changes = []

        for _ in range(n_repeats):

            perturbed = X.copy()

            perturbed[feature] = rng.permutation(
                X[feature].to_numpy()
            )

            perturbed_scores = get_attack_scores(
                "IsolationForest",
                model,
                perturbed,
            )

            score_change = np.mean(
                np.abs(
                    baseline_scores
                    - perturbed_scores
                )
            )

            changes.append(score_change)

        importances.append(
            float(np.mean(changes))
        )

    return np.asarray(
        importances,
        dtype=float,
    )


# ============================================================
# UNIFIED INTERFACE
# ============================================================

def compute_feature_importance(
    model_name: str,
    artifact: ModelArtifact,
    calibration: pd.DataFrame | None = None,
    seed: int = PRIMARY_SEED,
) -> pd.DataFrame:
    """Return raw importances and normalized weights in training order.

    Isolation Forest requires benign validation records for permutation.
    """

    model = artifact["model"]
    features = list(artifact["features"])

    if model_name == "RandomForest":

        raw_importance = (
            random_forest_importance(model)
        )

        method = "impurity"

    elif model_name == "XGBoost":

        raw_importance = xgboost_importance(
            model,
            features,
        )

        method = "gain"

    elif model_name == "IsolationForest":

        if calibration is None:

            raise ValueError(
                "Calibration data is required "
                "for IsolationForest."
            )

        raw_importance = (
            isolation_forest_importance(
                model,
                calibration,
                features,
                seed=seed,
            )
        )

        method = "anomaly_score_perturbation"

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if len(raw_importance) != len(features):
        raise ValueError("Importance length mismatch.")

    weights = normalize_importance(
        raw_importance
    )

    result = pd.DataFrame({
        "feature": features,
        "raw_importance": raw_importance,
        "weight": weights,
        "model": model_name,
        "importance_method": method,
    })

    assert np.isfinite(
        result["weight"]
    ).all()

    assert (result["weight"] >= 0).all()

    assert np.isclose(
        result["weight"].sum(),
        1.0,
    )

    return result
