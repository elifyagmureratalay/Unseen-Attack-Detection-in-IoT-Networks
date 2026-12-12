"""Check percentile normalization and fusion on held-out scores."""

import numpy as np
import pytest

from src.hybrid_monitor import (
    compute_hybrid_scores,
    fit_hybrid_monitor,
    fit_percentile_normalizer,
    transform_percentile,
)


def test_percentiles_include_all_ties_and_clip_to_sample_range() -> None:
    normalizer = fit_percentile_normalizer([0.2, 0.8, 0.2, 0.1])
    values = transform_percentile([0.0, 0.2, 0.9], normalizer)
    np.testing.assert_equal(values, [0, 0.75, 1])


def test_hybrid_uses_frozen_percentiles_and_feature_weight() -> None:
    artifact = fit_hybrid_monitor([0.1, 0.2], [0.7, 0.8], alpha=0.25)
    output = compute_hybrid_scores([0.1, 0.9], [0.8, 0.1], artifact)
    np.testing.assert_equal(output["weighted_normalized"], [0.5, 1.0])
    np.testing.assert_equal(output["prediction_normalized"], [1.0, 0.0])
    np.testing.assert_equal(output["hybrid"], [0.875, 0.25])
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_hybrid_scores([0.1, 0.9], [0.8], artifact)


@pytest.mark.parametrize("scores", [[], [np.nan], [[0.1, 0.2]]])
def test_invalid_normalizer_samples_are_rejected(scores: list) -> None:
    with pytest.raises(ValueError):
        fit_percentile_normalizer(scores)
