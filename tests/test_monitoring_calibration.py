"""Exercise validation-only degradation labels and warning calibration."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring_calibration import (
    assign_degradation_labels,
    calibrate_max_f1,
    calibrate_monitor,
    compute_reliability_baseline,
    prepare_calibration_arrays,
)


def test_loss_direction_margin_and_missing_labels() -> None:
    baseline = compute_reliability_baseline(pd.DataFrame({
        "balanced_accuracy": [0.75, np.nan, 1.0],
        "fpr": [0.0, 0.125, 0.5],
    }))
    batches = pd.DataFrame({
        "balanced_accuracy": [0.75, np.nan, 1.0],
        "fpr": [0.25, 0.0, np.nan],
    })
    labeled = assign_degradation_labels(batches, baseline, margin=0.125)
    np.testing.assert_equal(
        labeled["ba_loss"].to_numpy(), [0.125, np.nan, -0.125]
    )
    np.testing.assert_equal(labeled["ba_degraded"].to_numpy(), [1, np.nan, 0])
    np.testing.assert_equal(labeled["fpr_degraded"].to_numpy(), [1, 0, np.nan])
    assert "ba_loss" not in batches


def test_calibration_drops_nonfinite_pairs_and_checks_binary_labels() -> None:
    scores, labels = prepare_calibration_arrays(
        [0.7, np.inf, 0.1], [1, 0, np.nan]
    )
    np.testing.assert_equal(scores, [0.7])
    np.testing.assert_equal(labels, [1])
    with pytest.raises(ValueError, match="Invalid degradation"):
        prepare_calibration_arrays([0.7], [2])


def test_max_warning_f1_prefers_higher_threshold_on_tie() -> None:
    # Warning on all four or only the highest score gives F1 = 2/3.
    result = calibrate_max_f1([0.1, 0.2, 0.3, 0.4], [1, 0, 0, 1], [0.9])
    assert result["threshold"] == 0.4


@pytest.mark.parametrize("degraded", [0, 1])
def test_single_class_fallback_depends_on_available_negatives(
    degraded: int,
) -> None:
    result = calibrate_monitor([0.1, 0.2], [degraded, degraded], [0.0, 1.0])
    fallback = np.nextafter(0.95, np.inf)
    assert result["max_warning_f1"]["threshold"] == fallback
    fwr = result["fwr_5_percent"]
    assert fwr["single_class_calibration"]
    if degraded:
        assert fwr["threshold"] == fallback
        assert fwr["calibration_method"] == "reference_quantile_fallback"
    else:
        assert fwr["threshold"] == np.nextafter(0.2, np.inf)
        assert fwr["calibration_method"] == "fwr_constrained"
