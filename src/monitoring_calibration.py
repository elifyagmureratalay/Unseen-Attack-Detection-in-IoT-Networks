"""
Validation-only reliability and warning threshold calibration.
"""

from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pandas import DataFrame

from src.reliability_config import (
    DEGRADATION_MARGIN,
    WARNING_QUANTILE,
    TARGET_FALSE_WARNING_RATE,
)


class WarningCalibration(TypedDict):
    """A warning cutoff and the validation conditions used to select it."""

    threshold: float
    calibration_method: str
    single_class_calibration: bool


def compute_reliability_baseline(
    baseline_results: DataFrame,
) -> dict[str, float | int]:
    """Return median validation balanced accuracy and FPR, ignoring NaN."""

    ba = baseline_results[
        "balanced_accuracy"
    ].dropna()

    fpr = baseline_results[
        "fpr"
    ].dropna()

    if len(ba) == 0:
        raise ValueError(
            "No valid baseline balanced accuracy values."
        )

    if len(fpr) == 0:
        raise ValueError(
            "No valid baseline FPR values."
        )

    return {
        "baseline_balanced_accuracy": float(
            ba.median()
        ),
        "baseline_fpr": float(
            fpr.median()
        ),
        "baseline_batches": len(baseline_results),
    }


# ============================================================
# DEGRADATION LABELS
# ============================================================

def assign_degradation_labels(
    results: DataFrame,
    baseline: dict[str, float | int],
    margin: float = DEGRADATION_MARGIN,
) -> DataFrame:
    """Label balanced accuracy drops and FPR increases on a copy of results.

    Losses at the margin count as degraded. Missing metrics stay unlabeled.
    """

    df = results.copy()

    df["ba_loss"] = (
        baseline["baseline_balanced_accuracy"]
        - df["balanced_accuracy"]
    )

    df["fpr_increase"] = (
        df["fpr"]
        - baseline["baseline_fpr"]
    )

    df["ba_degraded"] = np.where(
        df["ba_loss"].notna(),
        (df["ba_loss"] >= margin).astype(int),
        np.nan,
    )

    df["fpr_degraded"] = np.where(
        df["fpr_increase"].notna(),
        (df["fpr_increase"] >= margin).astype(int),
        np.nan,
    )

    return df


# ============================================================
# CALIBRATION DATA VALIDATION
# ============================================================

def prepare_calibration_arrays(
    scores: ArrayLike,
    degraded: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Keep finite pairs and reject empty, misaligned or nonbinary labels."""

    scores = np.asarray(
        scores,
        dtype=float,
    )

    degraded = np.asarray(
        degraded,
        dtype=float,
    )

    if scores.shape != degraded.shape:
        raise ValueError(
            "Score and label shape mismatch."
        )

    valid = (
        np.isfinite(scores)
        & np.isfinite(degraded)
    )

    scores = scores[valid]
    degraded = degraded[valid]

    if len(scores) == 0:
        raise ValueError(
            "No valid calibration samples."
        )

    if not np.isin(degraded, [0, 1]).all():
        raise ValueError(
            "Invalid degradation labels."
        )

    return scores, degraded.astype(int)


# ============================================================
# QUANTILE FALLBACK
# ============================================================

def quantile_fallback(
    reference_scores: ArrayLike,
    quantile: float = WARNING_QUANTILE,
) -> float:
    """Return the next float above the quantile of finite reference scores."""

    scores = np.asarray(
        reference_scores,
        dtype=float,
    )

    scores = scores[np.isfinite(scores)]

    if len(scores) == 0:
        raise ValueError(
            "No valid fallback reference scores."
        )

    threshold = np.quantile(
        scores,
        quantile,
    )

    return float(
        np.nextafter(
            threshold,
            np.inf,
        )
    )


# ============================================================
# MAXIMUM WARNING F1
# ============================================================

def calibrate_max_f1(
    scores: ArrayLike,
    degraded: ArrayLike,
    reference_scores: ArrayLike,
) -> WarningCalibration:
    """Maximize warning F1, favoring higher thresholds for near ties.

    With a single calibration class, use the reference quantile instead.
    """

    scores, degraded = (
        prepare_calibration_arrays(
            scores,
            degraded,
        )
    )

    if len(np.unique(degraded)) < 2:

        return {
            "threshold": quantile_fallback(
                reference_scores
            ),
            "calibration_method": (
                "reference_quantile_fallback"
            ),
            "single_class_calibration": True,
        }

    candidates = np.append(
        np.unique(scores),
        np.nextafter(
            scores.max(),
            np.inf,
        ),
    )

    best_threshold = None
    best_f1 = -1.0

    for threshold in candidates:

        warnings = scores >= threshold

        tp = np.sum(
            warnings & (degraded == 1)
        )

        fp = np.sum(
            warnings & (degraded == 0)
        )

        fn = np.sum(
            (~warnings) & (degraded == 1)
        )

        denominator = (
            2 * tp + fp + fn
        )

        f1 = (
            2 * tp / denominator
            if denominator > 0
            else 0.0
        )

        # Prefer the higher threshold when
        # multiple candidates achieve equal F1.

        if (
            f1 > best_f1
            or (
                np.isclose(f1, best_f1)
                and threshold > best_threshold
            )
        ):

            best_f1 = float(f1)
            best_threshold = float(threshold)

    return {
        "threshold": best_threshold,
        "calibration_method": "max_warning_f1",
        "single_class_calibration": False,
    }


# ============================================================
# FALSE WARNING RATE-CONSTRAINED THRESHOLD
# ============================================================

def calibrate_low_fwr(
    scores: ArrayLike,
    degraded: ArrayLike,
    reference_scores: ArrayLike,
    target_fwr: float = TARGET_FALSE_WARNING_RATE,
) -> WarningCalibration:
    """Constrain false warnings among non-degraded calibration batches.

    Use the reference quantile only when no non-degraded batches exist.
    """

    if not 0 <= target_fwr < 1:
        raise ValueError("Invalid target FWR.")

    scores, degraded = (
        prepare_calibration_arrays(
            scores,
            degraded,
        )
    )

    non_degraded_scores = np.sort(
        scores[degraded == 0]
    )

    if len(non_degraded_scores) == 0:

        return {
            "threshold": quantile_fallback(
                reference_scores
            ),
            "calibration_method": (
                "reference_quantile_fallback"
            ),
            "single_class_calibration": True,
        }

    max_false_warnings = int(
        np.floor(
            target_fwr
            * len(non_degraded_scores)
        )
    )

    index = (
        len(non_degraded_scores)
        - max_false_warnings
        - 1
    )

    threshold = np.nextafter(
        non_degraded_scores[index],
        np.inf,
    )

    return {
        "threshold": float(threshold),
        "calibration_method": "fwr_constrained",
        "single_class_calibration": (
            len(np.unique(degraded)) < 2
        ),
    }


# ============================================================
# UNIFIED WARNING THRESHOLD CALIBRATION
# ============================================================

def calibrate_monitor(
    scores: ArrayLike,
    degraded: ArrayLike,
    reference_scores: ArrayLike,
) -> dict[str, WarningCalibration]:
    """Fit both the warning F1 and false warning rate strategies."""

    return {
        "max_warning_f1": calibrate_max_f1(
            scores,
            degraded,
            reference_scores,
        ),

        "fwr_5_percent": calibrate_low_fwr(
            scores,
            degraded,
            reference_scores,
        ),
    }
