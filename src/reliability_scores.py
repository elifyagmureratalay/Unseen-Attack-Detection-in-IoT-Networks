"""
Feature-based distribution shift scores.

Supports legacy Mean KS, all-feature Mean KS,
Max KS and model-aware Weighted KS.
"""

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

from shift_monitor import MONITOR_FEATURES


# ============================================================
# INDIVIDUAL FEATURE KS STATISTICS
# ============================================================

def compute_feature_ks(
    reference,
    batch,
    features,
):

    features = list(features)

    if not features:
        raise ValueError("No features provided.")

    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names.")

    if len(reference) == 0 or len(batch) == 0:
        raise ValueError("Empty reference or batch.")

    scores = {}

    for feature in features:

        if feature not in reference.columns:
            raise ValueError(
                f"Missing reference feature: {feature}"
            )

        if feature not in batch.columns:
            raise ValueError(
                f"Missing batch feature: {feature}"
            )

        ref_values = reference[
            feature
        ].to_numpy(dtype=float)

        batch_values = batch[
            feature
        ].to_numpy(dtype=float)

        if not np.isfinite(ref_values).all():
            raise ValueError(
                f"Invalid reference values: {feature}"
            )

        if not np.isfinite(batch_values).all():
            raise ValueError(
                f"Invalid batch values: {feature}"
            )

        result = ks_2samp(
            ref_values,
            batch_values,
        )

        scores[feature] = float(
            result.statistic
        )

    scores = pd.Series(
        scores,
        name="ks_statistic",
        dtype=float,
    )

    assert scores.between(0, 1).all()

    return scores


# ============================================================
# MEAN KS
# ============================================================

def compute_mean_ks(feature_scores):

    return float(
        feature_scores.mean()
    )


# ============================================================
# MAX KS
# ============================================================

def compute_max_ks(feature_scores):

    return float(
        feature_scores.max()
    )


# ============================================================
# LEGACY MEAN KS
# ============================================================

def compute_legacy_mean_ks(feature_scores):

    missing = set(
        MONITOR_FEATURES
    ) - set(feature_scores.index)

    if missing:
        raise ValueError(
            f"Missing legacy features: {missing}"
        )

    return float(
        feature_scores.loc[
            MONITOR_FEATURES
        ].mean()
    )


# ============================================================
# WEIGHTED KS
# ============================================================

def compute_weighted_ks(
    feature_scores,
    importance,
):

    if importance["feature"].duplicated().any():
        raise ValueError(
            "Duplicate importance features."
        )

    weights = importance.set_index(
        "feature"
    )["weight"]

    if set(weights.index) != set(
        feature_scores.index
    ):
        raise ValueError(
            "Feature importance schema mismatch."
        )

    # Align by feature name, not by row order.

    weights = weights.reindex(
        feature_scores.index
    )

    if not np.isfinite(weights).all():
        raise ValueError("Invalid weights.")

    if (weights < 0).any():
        raise ValueError("Negative weights.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(
            "Weights must sum to one."
        )

    weighted_score = np.dot(
        feature_scores.to_numpy(),
        weights.to_numpy(),
    )

    return float(weighted_score)


# ============================================================
# UNIFIED SHIFT SCORE CALCULATION
# ============================================================

def aggregate_shift_scores(
    feature_scores,
    importance,
):

    result = {
        "legacy_mean_ks": (
            compute_legacy_mean_ks(feature_scores)
        ),

        "mean_ks": (
            compute_mean_ks(feature_scores)
        ),

        "max_ks": (
            compute_max_ks(feature_scores)
        ),

        "weighted_ks": (
            compute_weighted_ks(
                feature_scores,
                importance,
            )
        ),

        "max_shift_feature": str(
            feature_scores.idxmax()
        ),
    }

    for method in [
        "legacy_mean_ks",
        "mean_ks",
        "max_ks",
        "weighted_ks",
    ]:

        assert (
            -1e-12
            <= result[method]
            <= 1 + 1e-12
        )

    assert (
        result["mean_ks"]
        <= result["max_ks"] + 1e-12
    )

    assert (
        result["weighted_ks"]
        <= result["max_ks"] + 1e-12
    )

    return result


def compute_distribution_shift(
    reference,
    batch,
    features,
    importance,
):

    feature_scores = compute_feature_ks(
        reference,
        batch,
        features,
    )

    aggregated = aggregate_shift_scores(
        feature_scores,
        importance,
    )

    return {
        "aggregated": aggregated,
        "feature_scores": feature_scores,
    }