"""
Hybrid feature-based and prediction-based monitoring.

Normalization parameters are fitted on validation
scores only and reused during test evaluation.
"""

import numpy as np

from reliability_config import HYBRID_ALPHA


def fit_percentile_normalizer(scores):

    scores = np.asarray(
        scores,
        dtype=float,
    )

    if scores.ndim != 1:
        raise ValueError("Scores must be one-dimensional.")

    if len(scores) == 0:
        raise ValueError("Empty calibration scores.")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid calibration scores.")

    return np.sort(scores)


def transform_percentile(
    scores,
    calibration_scores,
):

    scores = np.asarray(
        scores,
        dtype=float,
    )

    calibration_scores = np.asarray(
        calibration_scores,
        dtype=float,
    )

    if len(calibration_scores) == 0:
        raise ValueError("Empty normalizer.")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid monitoring scores.")

    percentiles = np.searchsorted(
        calibration_scores,
        scores,
        side="right",
    ) / len(calibration_scores)

    return percentiles


def fit_hybrid_monitor(
    weighted_ks_scores,
    prediction_ks_scores,
    alpha=HYBRID_ALPHA,
):

    if not 0 <= alpha <= 1:
        raise ValueError("Invalid hybrid alpha.")

    return {
        "alpha": float(alpha),

        "weighted_normalizer": (
            fit_percentile_normalizer(
                weighted_ks_scores
            )
        ),

        "prediction_normalizer": (
            fit_percentile_normalizer(
                prediction_ks_scores
            )
        ),
    }


def compute_hybrid_scores(
    weighted_ks_scores,
    prediction_ks_scores,
    artifact,
):

    weighted_normalized = (
        transform_percentile(
            weighted_ks_scores,
            artifact["weighted_normalizer"],
        )
    )

    prediction_normalized = (
        transform_percentile(
            prediction_ks_scores,
            artifact["prediction_normalizer"],
        )
    )

    if (
        weighted_normalized.shape
        != prediction_normalized.shape
    ):
        raise ValueError("Score shape mismatch.")

    alpha = artifact["alpha"]

    hybrid_scores = (
        alpha * weighted_normalized
        + (1 - alpha)
        * prediction_normalized
    )

    assert np.all(
        (hybrid_scores >= 0)
        & (hybrid_scores <= 1)
    )

    return {
        "weighted_normalized": (
            weighted_normalized
        ),

        "prediction_normalized": (
            prediction_normalized
        ),

        "hybrid": hybrid_scores,
    }