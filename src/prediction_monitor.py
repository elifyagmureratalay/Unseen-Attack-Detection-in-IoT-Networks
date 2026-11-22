"""
Label-free prediction-based reliability monitoring.

Uses model output distributions without access
to the ground-truth labels of incoming traffic.
"""

import numpy as np

from scipy.stats import ks_2samp

from train_models import get_attack_scores


SUPERVISED_MODELS = [
    "RandomForest",
    "XGBoost",
]


# ============================================================
# SCORE VALIDATION
# ============================================================

def validate_scores(scores):

    scores = np.asarray(
        scores,
        dtype=float,
    )

    if scores.ndim != 1:
        raise ValueError("Scores must be one-dimensional.")

    if len(scores) == 0:
        raise ValueError("Empty score array.")

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prediction scores.")

    return scores


# ============================================================
# KS STATISTIC
# ============================================================

def compute_score_ks(
    reference_scores,
    batch_scores,
):

    reference_scores = validate_scores(
        reference_scores
    )

    batch_scores = validate_scores(
        batch_scores
    )

    result = ks_2samp(
        reference_scores,
        batch_scores,
    )

    return float(result.statistic)


# ============================================================
# SUPERVISED MODEL CONFIDENCE
# ============================================================

def compute_prediction_confidence(scores):

    scores = validate_scores(scores)

    if np.any(
        (scores < 0) | (scores > 1)
    ):
        raise ValueError(
            "Probability scores must be in [0, 1]."
        )

    return np.maximum(
        scores,
        1.0 - scores,
    )


# ============================================================
# DECISION MARGIN
# ============================================================

def compute_decision_margin(
    scores,
    threshold,
):

    scores = validate_scores(scores)

    if not np.isfinite(threshold):
        raise ValueError("Invalid threshold.")

    return np.abs(
        scores - threshold
    )


# ============================================================
# MODEL OUTPUT DISTRIBUTION
# ============================================================

def extract_prediction_signals(
    model_name,
    artifact,
    data,
    threshold,
):

    scores = get_attack_scores(
        model_name,
        artifact["model"],
        data[artifact["features"]],
    )

    scores = validate_scores(scores)

    signals = {
        "score": scores,

        "decision_margin": (
            compute_decision_margin(
                scores,
                threshold,
            )
        ),

        "prediction": (
            scores >= threshold
        ).astype(int),
    }

    if model_name in SUPERVISED_MODELS:

        signals["confidence"] = (
            compute_prediction_confidence(
                scores
            )
        )

    elif model_name == "IsolationForest":

        signals["confidence"] = None

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return signals


# ============================================================
# PREDICTION DISTRIBUTION SHIFT
# ============================================================

def compute_prediction_shift(
    reference_signals,
    batch_signals,
):

    prediction_ks = compute_score_ks(
        reference_signals["score"],
        batch_signals["score"],
    )

    margin_ks = compute_score_ks(
        reference_signals["decision_margin"],
        batch_signals["decision_margin"],
    )

    confidence_ks = np.nan
    mean_confidence = np.nan

    if (
        reference_signals["confidence"] is not None
        and batch_signals["confidence"] is not None
    ):

        confidence_ks = compute_score_ks(
            reference_signals["confidence"],
            batch_signals["confidence"],
        )

        mean_confidence = float(
            np.mean(
                batch_signals["confidence"]
            )
        )

    reference_positive_rate = float(
        np.mean(
            reference_signals["prediction"]
        )
    )

    batch_positive_rate = float(
        np.mean(
            batch_signals["prediction"]
        )
    )

    return {
        "prediction_ks": prediction_ks,

        "confidence_ks": confidence_ks,

        "margin_ks": margin_ks,

        "mean_score": float(
            np.mean(batch_signals["score"])
        ),

        "mean_confidence": mean_confidence,

        "mean_decision_margin": float(
            np.mean(
                batch_signals["decision_margin"]
            )
        ),

        "predicted_attack_rate": (
            batch_positive_rate
        ),

        "predicted_attack_rate_shift": abs(
            batch_positive_rate
            - reference_positive_rate
        ),
    }