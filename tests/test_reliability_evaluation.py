"""Check missing classes, warning metrics and the loss sign convention."""

import numpy as np
import pytest

from src.reliability_evaluation import (
    compute_detection_metrics,
    compute_shift_loss_correlation,
    compute_warning_metrics,
)


def test_benign_only_batch_has_fpr_but_no_attack_recall() -> None:
    metrics = compute_detection_metrics([0, 0], [1, 0], [0.9, 0.1])
    assert metrics["fpr"] == 0.5
    for name in ("recall", "fnr", "f1", "balanced_accuracy", "roc_auc"):
        assert np.isnan(metrics[name])


def test_warning_counts_and_ranking_use_separate_validity_masks() -> None:
    metrics = compute_warning_metrics(
        degraded=[1, 0, 1, 0, np.nan, 0],
        warnings=[1, 1, 0, 0, 1, np.nan],
        monitoring_scores=[0.9, 0.8, np.nan, 0.1, 0.9, 0.3],
    )
    assert metrics["evaluated_batches"] == 4
    assert metrics["warning_f1"] == 0.5
    assert metrics["false_warning_rate"] == 0.5
    assert metrics["warning_auroc"] == 1
    assert metrics["warning_average_precision"] == 1


def test_increasing_shift_and_loss_have_positive_spearman_rho() -> None:
    result = compute_shift_loss_correlation(
        [0.2, 0.1, np.inf, 0.4, 0.5], [0.1, -0.2, 0.3, 0.4, np.nan]
    )
    assert result["valid_samples"] == 3
    assert result["spearman_correlation"] == pytest.approx(1.0)


@pytest.mark.parametrize("scores", [[1, 1, 1], [1, 2, np.nan]])
def test_correlation_requires_variation_and_three_pairs(scores: list) -> None:
    result = compute_shift_loss_correlation(scores, [0, 1, 2])
    assert np.isnan(result["spearman_correlation"])
    assert np.isnan(result["spearman_pvalue"])
