"""
Hybrid feature-based and prediction-based monitoring.

Normalization parameters are fitted on validation
scores only and reused during test evaluation.
"""

from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.reliability_config import HYBRID_ALPHA


class HybridMonitor(TypedDict):
    """Frozen calibration samples and the weight of the feature score."""

    alpha: float
    weighted_normalizer: NDArray[np.float64]
    prediction_normalizer: NDArray[np.float64]


def fit_percentile_normalizer(scores: ArrayLike) -> NDArray[np.float64]:
    """Sort a nonempty vector of finite validation scores for later lookup."""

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
    scores: ArrayLike,
    calibration_scores: ArrayLike,
) -> NDArray[np.float64]:
    """Find each score's upper percentile in the sorted calibration set."""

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
    weighted_ks_scores: ArrayLike,
    prediction_ks_scores: ArrayLike,
    alpha: float = HYBRID_ALPHA,
) -> HybridMonitor:
    """Fit separate empirical distributions and store the feature weight."""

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
    weighted_ks_scores: ArrayLike,
    prediction_ks_scores: ArrayLike,
    artifact: HybridMonitor,
) -> dict[str, NDArray[np.float64]]:
    """Return paired score percentiles and their weighted average."""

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
