"""Feature distribution shift monitoring."""
import numpy as np

from scipy.stats import ks_2samp


MONITOR_FEATURES = [
    "Header_Length",
    "Time_To_Live",
    "Rate",
    "IAT",
    "Tot size",
    "AVG",
    "Std",
    "Variance",
]


def compute_ks_scores(reference, batch):

    scores = {}

    for feature in MONITOR_FEATURES:

        result = ks_2samp(
            reference[feature].to_numpy(),
            batch[feature].to_numpy(),
        )

        scores[feature] = float(
            result.statistic
        )

    return scores


def aggregate_ks_score(scores):

    return float(
        np.mean(list(scores.values()))
    )


def select_warning_threshold(ks_scores, degraded):

    ks_scores = np.asarray(ks_scores)
    degraded = np.asarray(degraded, dtype=int)

    if len(np.unique(degraded)) < 2:

        return (
            float(np.quantile(ks_scores, 0.95)),
            "quantile_fallback",
        )

    candidates = np.append(
        np.unique(ks_scores),
        np.nextafter(ks_scores.max(), np.inf),
    )

    best_threshold = None
    best_f1 = -1

    for threshold in candidates:

        warnings = ks_scores >= threshold

        tp = np.sum(warnings & (degraded == 1))
        fp = np.sum(warnings & (degraded == 0))
        fn = np.sum(~warnings & (degraded == 1))

        denominator = 2 * tp + fp + fn

        f1 = (
            2 * tp / denominator
            if denominator else 0
        )

        if (
            f1 > best_f1
            or (
                f1 == best_f1
                and threshold > best_threshold
            )
        ):

            best_f1 = f1
            best_threshold = threshold

    return float(best_threshold), "validation_f1"