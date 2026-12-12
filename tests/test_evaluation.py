"""Check Phase 1 detection metrics and validation cutoffs."""

import numpy as np
import pytest

from src.evaluation import (
    evaluate_predictions,
    select_fpr_threshold,
    select_threshold,
)


def test_detection_uses_attack_as_positive_class() -> None:
    scores = np.array([0.1, 0.8, 0.7, 0.9, 0.2])
    metrics = evaluate_predictions([0, 0, 1, 1, 1], scores >= 0.5, scores)
    assert metrics == pytest.approx({
        "tp": 2, "fp": 1, "tn": 1, "fn": 1,
        "accuracy": 3 / 5, "precision": 2 / 3, "recall": 2 / 3,
        "f1": 2 / 3, "fpr": 1 / 2, "fnr": 1 / 3, "roc_auc": 4 / 6,
    })


def test_max_f1_threshold_recovers_a_clean_separation() -> None:
    threshold, f1 = select_threshold([0, 1, 1, 0], [0.2, 0.7, 0.9, 0.3])
    assert threshold == 0.7
    assert f1 == pytest.approx(1.0)


def test_low_fpr_threshold_excludes_tied_benign_scores() -> None:
    scores = np.array([0.1, 0.6, 0.6, 0.9, 0.99])
    threshold = select_fpr_threshold([0, 0, 0, 0, 1], scores, target_fpr=0.5)
    assert threshold == np.nextafter(0.6, np.inf)
    assert np.count_nonzero(scores[:4] >= threshold) == 1


def test_low_fpr_threshold_requires_benign_validation_data() -> None:
    with pytest.raises(ValueError, match="No benign"):
        select_fpr_threshold([1, 1], [0.2, 0.7])
