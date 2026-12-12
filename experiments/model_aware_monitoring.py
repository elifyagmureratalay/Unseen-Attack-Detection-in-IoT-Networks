"""
Model-aware distribution shift monitoring.

Calibrates feature-based monitoring methods using
training and validation data only.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.reliability_config import (
    HELD_OUT_FAMILIES,
    MODEL_NAMES,
    PRIMARY_SEED,
    REFERENCE_SIZE,
    REFERENCE_ATTACK_PREVALENCE,
    TARGET_FALSE_WARNING_RATE,
    RELIABILITY_METRICS_DIR,
    RELIABILITY_CALIBRATION_DIR,
)

from src.reliability_data import load_reliability_data

from src.batch_generator import TrafficBatch
from src.calibration_batches import (
    make_baseline_batches,
    make_monitor_calibration_batches,
)

from src.feature_importance import (
    compute_feature_importance,
)

from src.reliability_scores import (
    compute_feature_ks,
    aggregate_shift_scores,
)

from src.reliability_evaluation import (
    compute_detection_metrics,
    compute_warning_metrics,
    compute_shift_loss_correlation,
)

from src.monitoring_calibration import (
    compute_reliability_baseline,
    assign_degradation_labels,
    calibrate_monitor,
)

from src.train_models import ModelArtifact, get_attack_scores

from experiments.attack_prevalence_experiment import (
    calibrate_thresholds,
)


class PreparedBatch(TrafficBatch):
    """A sampled batch with precomputed per-feature shift statistics."""

    feature_scores: pd.Series


FEATURE_MONITORING_METHODS = [
    "legacy_mean_ks",
    "mean_ks",
    "max_ks",
    "weighted_ks",
]


# ============================================================
# TRAINING REFERENCE
# ============================================================

def make_training_reference(
    train: pd.DataFrame,
    seed: int = PRIMARY_SEED,
) -> pd.DataFrame:
    """Draw the fixed reference mixture from permitted training rows."""

    attack_count = round(
        REFERENCE_SIZE
        * REFERENCE_ATTACK_PREVALENCE
    )

    benign_count = (
        REFERENCE_SIZE - attack_count
    )

    benign = train[train["label"] == 0]

    attacks = train[train["label"] == 1]

    reference = pd.concat([
        benign.sample(
            n=benign_count,
            random_state=seed,
        ),
        attacks.sample(
            n=attack_count,
            random_state=seed,
        ),
    ], ignore_index=True)

    assert len(reference) == REFERENCE_SIZE

    return reference


# ============================================================
# PRECOMPUTE FEATURE SHIFT SCORES
# ============================================================

def prepare_batch_shift_scores(
    batches: list[TrafficBatch],
    reference: pd.DataFrame,
    features: list[str],
) -> list[PreparedBatch]:
    """Cache one KS statistic per feature and batch for reuse across models."""

    prepared = []

    for item in batches:

        feature_scores = compute_feature_ks(
            reference=reference,
            batch=item["data"],
            features=features,
        )

        prepared.append({
            **item,
            "feature_scores": feature_scores,
        })

    return prepared


# ============================================================
# MODEL-SPECIFIC BATCH EVALUATION
# ============================================================

def evaluate_model_batches(
    batches: list[PreparedBatch],
    model_name: str,
    artifact: ModelArtifact,
    thresholds: dict[str, float],
    importance: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    """Combine model-weighted shifts with detection metrics at each cutoff."""

    rows = []

    for item in batches:

        batch = item["data"]

        shift_scores = aggregate_shift_scores(
            item["feature_scores"],
            importance,
        )

        attack_scores = get_attack_scores(
            model_name,
            artifact["model"],
            batch[artifact["features"]],
        ).astype(float)

        for threshold_method, threshold in (
            thresholds.items()
        ):

            predictions = (
                attack_scores >= threshold
            ).astype(int)

            metrics = compute_detection_metrics(
                y_true=batch["label"],
                y_pred=predictions,
                scores=attack_scores,
            )

            metadata = {
                key: value
                for key, value in item.items()
                if key not in [
                    "data",
                    "feature_scores",
                ]
            }

            rows.append({
                **metadata,
                "split": split,
                "model": model_name,
                "threshold_method": (
                    threshold_method
                ),
                "ids_threshold": threshold,
                **shift_scores,
                **metrics,
            })

    return pd.DataFrame(rows)


# ============================================================
# MONITORING CALIBRATION
# ============================================================

def calibrate_feature_monitors(
    baseline_results: pd.DataFrame,
    calibration_results: pd.DataFrame,
    family: str,
    model_name: str,
    monitoring_methods: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label validation losses and fit warning cutoffs for each monitor."""

    if monitoring_methods is None:
        monitoring_methods = FEATURE_MONITORING_METHODS

    all_labeled = []
    threshold_rows = []

    for threshold_method in (
        baseline_results["threshold_method"].unique()
    ):

        baseline_df = baseline_results[
            baseline_results["threshold_method"]
            == threshold_method
        ].copy()

        calibration_df = calibration_results[
            calibration_results["threshold_method"]
            == threshold_method
        ].copy()

        baseline = compute_reliability_baseline(
            baseline_df
        )

        baseline_df = assign_degradation_labels(
            baseline_df,
            baseline,
        )

        calibration_df = assign_degradation_labels(
            calibration_df,
            baseline,
        )

        all_labeled.extend([
            baseline_df,
            calibration_df,
        ])

        # BA and FPR degradation are separate tasks.

        targets = {
            "balanced_accuracy": (
                "ba_degraded",
                "ba_loss",
            ),
            "fpr": (
                "fpr_degraded",
                "fpr_increase",
            ),
        }

        for target_name, (
            label_column,
            loss_column,
        ) in targets.items():

            valid = calibration_df[
                calibration_df[label_column].notna()
            ].copy()

            degraded = valid[label_column]

            for method in monitoring_methods:

                scores = valid[method]

                reference_scores = baseline_df[
                    method
                ]

                calibration = calibrate_monitor(
                    scores=scores,
                    degraded=degraded,
                    reference_scores=reference_scores,
                )

                # A positive correlation with loss links larger monitor
                # scores to greater degradation during calibration.
                correlation = (
                    compute_shift_loss_correlation(
                        scores,
                        valid[loss_column],
                    )
                )

                for warning_strategy, details in (
                    calibration.items()
                ):

                    warning_threshold = details[
                        "threshold"
                    ]

                    warnings = (
                        scores >= warning_threshold
                    ).astype(int)

                    metrics = compute_warning_metrics(
                        degraded=degraded,
                        warnings=warnings,
                        monitoring_scores=scores,
                    )

                    if (
                        details["calibration_method"]
                        == "fwr_constrained"
                    ):

                        assert (
                            metrics["false_warning_rate"]
                            <= TARGET_FALSE_WARNING_RATE
                            + 1e-9
                        )

                    threshold_rows.append({
                        "held_out_family": family,
                        "model": model_name,
                        "threshold_method": (
                            threshold_method
                        ),
                        "degradation_target": (
                            target_name
                        ),
                        "monitoring_method": method,
                        "warning_strategy": (
                            warning_strategy
                        ),
                        "warning_threshold": (
                            warning_threshold
                        ),
                        "calibration_method": (
                            details["calibration_method"]
                        ),
                        "single_class_calibration": (
                            details[
                                "single_class_calibration"
                            ]
                        ),
                        **baseline,
                        **metrics,
                        **correlation,
                    })

    return (
        pd.concat(
            all_labeled,
            ignore_index=True,
        ),
        pd.DataFrame(threshold_rows),
    )


# ============================================================
# MAIN CALIBRATION EXPERIMENT
# ============================================================

def main() -> None:
    """Estimate importance weights and calibrate the feature monitors."""

    RELIABILITY_METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RELIABILITY_CALIBRATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_importances = []
    all_batch_results = []
    all_thresholds = []

    for family in HELD_OUT_FAMILIES:

        print("\n" + "=" * 60)
        print("HELD-OUT FAMILY:", family)
        print("=" * 60)

        data = load_reliability_data(family)

        roles = data["validation_roles"]

        reference = make_training_reference(
            data["train"]
        )

        assert family not in set(
            reference["attack_family"]
        )

        baseline_batches = make_baseline_batches(
            roles["reliability_reference"],
            family,
        )

        calibration_batches = (
            make_monitor_calibration_batches(
                roles["monitor_calibration"],
                family,
            )
        )

        print(
            "Baseline batches:",
            len(baseline_batches),
        )

        print(
            "Calibration batches:",
            len(calibration_batches),
        )

        baseline_prepared = (
            prepare_batch_shift_scores(
                baseline_batches,
                reference,
                data["features"],
            )
        )

        calibration_prepared = (
            prepare_batch_shift_scores(
                calibration_batches,
                reference,
                data["features"],
            )
        )

        for name in MODEL_NAMES:

            print("\nMODEL:", name)

            artifact = joblib.load(
                ROOT_DIR
                / "models"
                / "loafo"
                / family
                / f"{name}.joblib"
            )

            assert (
                artifact["held_out_family"]
                == family
            )

            assert (
                artifact["features"]
                == data["features"]
            )

            thresholds, _ = (
                calibrate_thresholds(
                    name,
                    artifact,
                    roles["ids_threshold"],
                )
            )

            importance = compute_feature_importance(
                model_name=name,
                artifact=artifact,
                calibration=roles[
                    "reliability_reference"
                ],
            )

            importance["held_out_family"] = (
                family
            )

            all_importances.append(importance)

            baseline_results = (
                evaluate_model_batches(
                    baseline_prepared,
                    name,
                    artifact,
                    thresholds,
                    importance,
                    split="baseline",
                )
            )

            calibration_results = (
                evaluate_model_batches(
                    calibration_prepared,
                    name,
                    artifact,
                    thresholds,
                    importance,
                    split="calibration",
                )
            )

            labeled, monitor_thresholds = (
                calibrate_feature_monitors(
                    baseline_results,
                    calibration_results,
                    family,
                    name,
                )
            )

            all_batch_results.append(labeled)
            all_thresholds.append(
                monitor_thresholds
            )

            print(
                monitor_thresholds[
                    [
                        "threshold_method",
                        "degradation_target",
                        "monitoring_method",
                        "warning_strategy",
                        "degraded_batches",
                        "non_degraded_batches",
                        "warning_f1",
                        "false_warning_rate",
                    ]
                ].round(4).to_string(index=False)
            )

    # --------------------------------------------------------
    # COMBINE RESULTS
    # --------------------------------------------------------

    importance_df = pd.concat(
        all_importances,
        ignore_index=True,
    )

    batch_df = pd.concat(
        all_batch_results,
        ignore_index=True,
    )

    threshold_df = pd.concat(
        all_thresholds,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    assert len(importance_df) == 351

    assert len(batch_df) == 1494

    assert len(threshold_df) == 288

    assert not batch_df.duplicated([
        "held_out_family",
        "model",
        "threshold_method",
        "split",
        "batch_id",
    ]).any()

    assert set(batch_df["split"]) == {
        "baseline",
        "calibration",
    }

    assert batch_df[
        "unseen_attack_count"
    ].eq(0).all()

    for method in FEATURE_MONITORING_METHODS:

        assert batch_df[method].between(
            -1e-12,
            1 + 1e-12,
        ).all()

    for _, group in importance_df.groupby([
        "held_out_family",
        "model",
    ]):

        assert len(group) == 39

        assert np.isclose(
            group["weight"].sum(),
            1.0,
        )

    # --------------------------------------------------------
    # SAVE CALIBRATION ARTIFACTS
    # --------------------------------------------------------

    importance_df.to_csv(
        RELIABILITY_CALIBRATION_DIR
        / "feature_importance_weights.csv",
        index=False,
    )

    batch_df.to_csv(
        RELIABILITY_CALIBRATION_DIR
        / "feature_monitoring_calibration_batches.csv",
        index=False,
    )

    threshold_df.to_csv(
        RELIABILITY_CALIBRATION_DIR
        / "feature_monitoring_thresholds.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("FINAL CALIBRATION SUMMARY")
    print("=" * 60)

    print(
        "Feature importance rows:",
        len(importance_df),
    )

    print(
        "Calibration batch rows:",
        len(batch_df),
    )

    print(
        "Monitoring threshold rows:",
        len(threshold_df),
    )

    print(
        "\nALL MODEL-AWARE CALIBRATION CHECKS PASSED."
    )


if __name__ == "__main__":
    main()
