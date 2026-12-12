"""
Evaluation metrics for IDS reliability monitoring experiments.
"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import spearmanr
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


def safe_divide(numerator: float, denominator: float) -> float:
    """Return NaN if a metric has a zero denominator."""

    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


# ============================================================
# DETECTION METRICS
# ============================================================

def compute_detection_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    scores: ArrayLike | None = None,
) -> dict[str, float | int]:
    """Compute batch metrics, leaving undefined quantities as NaN.

    Benign-only batches have no attack F1 or balanced accuracy. Ranking
    metrics require both classes and continuous scores.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    recall = safe_divide(tp, tp + fn)

    precision = safe_divide(tp, tp + fp)

    fpr = safe_divide(fp, fp + tn)

    fnr = safe_divide(fn, fn + tp)

    specificity = safe_divide(tn, tn + fp)

    accuracy = safe_divide(
        tp + tn,
        tp + tn + fp + fn,
    )

    # Attack detection F1 is not applicable
    # when no actual attacks are present.

    if tp + fn == 0:
        f1 = np.nan
    else:
        f1 = safe_divide(
            2 * tp,
            2 * tp + fp + fn,
        )

    # Balanced accuracy requires both classes.

    if np.isnan(recall) or np.isnan(specificity):

        balanced_accuracy = np.nan

    else:

        balanced_accuracy = (
            recall + specificity
        ) / 2

    roc_auc = np.nan
    average_precision = np.nan

    if scores is not None:

        scores = np.asarray(scores)

        if len(np.unique(y_true)) == 2:

            roc_auc = roc_auc_score(
                y_true,
                scores,
            )

            average_precision = (
                average_precision_score(
                    y_true,
                    scores,
                )
            )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "attack_samples": int(tp + fn),
        "benign_samples": int(tn + fp),
    }


# ============================================================
# PERFORMANCE DEGRADATION
# ============================================================

def compute_performance_loss(
    baseline_performance: float,
    current_performance: float,
) -> float:
    """Compute the drop from baseline for a metric where higher is better."""

    if (
        np.isnan(baseline_performance)
        or np.isnan(current_performance)
    ):
        return np.nan

    return float(
        baseline_performance - current_performance
    )


def determine_degradation(
    performance_loss: float,
    margin: float = 0.05,
) -> int | float:
    """Flag losses at or above the margin, preserving NaN for missing loss."""

    if np.isnan(performance_loss):
        return np.nan

    return int(
        performance_loss >= margin
    )


# ============================================================
# MONITORING METRICS
# ============================================================

def compute_warning_metrics(
    degraded: ArrayLike,
    warnings: ArrayLike,
    monitoring_scores: ArrayLike | None = None,
) -> dict[str, float | int]:
    """Evaluate finite degradation and warning pairs.

    Ranking metrics additionally require finite scores for both classes.
    """

    degraded = np.asarray(
        degraded,
        dtype=float,
    )

    warnings = np.asarray(
        warnings,
        dtype=float,
    )

    valid = (
        np.isfinite(degraded)
        & np.isfinite(warnings)
    )

    degraded = degraded[valid].astype(int)
    warnings = warnings[valid].astype(int)

    tn, fp, fn, tp = confusion_matrix(
        degraded,
        warnings,
        labels=[0, 1],
    ).ravel()

    warning_precision = safe_divide(
        tp,
        tp + fp,
    )

    warning_recall = safe_divide(
        tp,
        tp + fn,
    )

    warning_f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    false_warning_rate = safe_divide(
        fp,
        fp + tn,
    )

    warning_auroc = np.nan
    warning_average_precision = np.nan

    if monitoring_scores is not None:

        scores = np.asarray(
            monitoring_scores,
            dtype=float,
        )[valid]

        finite = np.isfinite(scores)

        if len(np.unique(
            degraded[finite]
        )) == 2:

            warning_auroc = roc_auc_score(
                degraded[finite],
                scores[finite],
            )

            warning_average_precision = (
                average_precision_score(
                    degraded[finite],
                    scores[finite],
                )
            )

    return {
        "warning_precision": warning_precision,
        "warning_recall": warning_recall,
        "warning_f1": warning_f1,
        "false_warning_rate": false_warning_rate,
        "warning_auroc": warning_auroc,
        "warning_average_precision": (
            warning_average_precision
        ),
        "warning_tp": int(tp),
        "warning_tn": int(tn),
        "warning_fp": int(fp),
        "warning_fn": int(fn),
        "degraded_batches": int(tp + fn),
        "non_degraded_batches": int(tn + fp),
        "evaluated_batches": len(degraded),
    }


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def compute_shift_loss_correlation(
    monitoring_scores: ArrayLike,
    performance_losses: ArrayLike,
) -> dict[str, float | int]:
    """Correlate monitoring scores with performance loss using Spearman rho.

    In Phases 2 and 3, positive rho links higher scores to a larger
    balanced accuracy drop or FPR increase. Phase 1 uses balanced accuracy
    directly, so negative rho indicates the same direction of degradation.
    Constant inputs or fewer than three finite pairs yield NaN.
    """

    scores = np.asarray(
        monitoring_scores,
        dtype=float,
    )

    losses = np.asarray(
        performance_losses,
        dtype=float,
    )

    valid = (
        np.isfinite(scores)
        & np.isfinite(losses)
    )

    scores = scores[valid]
    losses = losses[valid]

    if (
        len(scores) < 3
        or np.unique(scores).size < 2
        or np.unique(losses).size < 2
    ):

        return {
            "spearman_correlation": np.nan,
            "spearman_pvalue": np.nan,
            "valid_samples": len(scores),
        }

    correlation, pvalue = spearmanr(
        scores,
        losses,
    )

    return {
        "spearman_correlation": float(correlation),
        "spearman_pvalue": float(pvalue),
        "valid_samples": len(scores),
    }
