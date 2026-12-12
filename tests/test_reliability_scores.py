"""Check feature-based shift statistics and alignment by feature name."""

import numpy as np
import pandas as pd
import pytest

from src.reliability_scores import (
    compute_distribution_shift,
    compute_feature_ks,
    compute_weighted_ks,
)
from src.shift_monitor import MONITOR_FEATURES


def test_shift_aggregates_distinguish_legacy_and_all_features() -> None:
    features = [*MONITOR_FEATURES, "extra"]
    reference = pd.DataFrame(0.0, index=range(4), columns=features)
    batch = reference.copy()
    batch["extra"] = 1.0
    legacy_weight = 0.5 / len(MONITOR_FEATURES)
    importance = pd.DataFrame({
        "feature": features[::-1],
        "weight": [0.5] + [legacy_weight] * len(MONITOR_FEATURES),
    })
    result = compute_distribution_shift(reference, batch, features, importance)
    summary = result["aggregated"]
    assert summary["max_shift_feature"] == "extra"
    assert summary["legacy_mean_ks"] == 0.0
    assert summary["mean_ks"] == pytest.approx(1 / len(features))
    assert summary["max_ks"] == 1.0
    assert summary["weighted_ks"] == 0.5


@pytest.mark.parametrize(
    ("names", "weights"),
    [
        (["a", "a"], [0.5, 0.5]),
        (["a", "c"], [0.5, 0.5]),
        (["a", "b"], [0.2, 0.5]),
        (["a", "b"], [-0.1, 1.1]),
        (["a", "b"], [np.nan, 1.0]),
    ],
)
def test_invalid_importance_is_rejected(
    names: list[str],
    weights: list[float],
) -> None:
    scores = pd.Series({"a": 0.0, "b": 0.5})
    importance = pd.DataFrame({"feature": names, "weight": weights})
    with pytest.raises(ValueError):
        compute_weighted_ks(scores, importance)


def test_nonfinite_feature_values_are_rejected() -> None:
    reference = pd.DataFrame({"a": [1.0]})
    batch = pd.DataFrame({"a": [np.inf]})
    with pytest.raises(ValueError, match="Invalid batch values"):
        compute_feature_ks(reference, batch, ["a"])
