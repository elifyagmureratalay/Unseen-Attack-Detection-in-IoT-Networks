"""
Final comparison of label-free reliability monitors.

Uses frozen validation-based calibration artifacts.
No test-based threshold optimization is performed.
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
    ATTACK_PREVALENCE_LEVELS,
    BATCHES_PER_SCENARIO,
    RELIABILITY_CALIBRATION_DIR,
    RELIABILITY_METRICS_DIR,
)

from src.reliability_data import load_reliability_data
from src.train_models import ModelArtifact

from src.batch_generator import TrafficBatch, make_traffic_batches

from experiments.model_aware_monitoring import (
    PreparedBatch,
    make_training_reference,
    prepare_batch_shift_scores,
    evaluate_model_batches,
)

from experiments.prediction_hybrid_calibration import (
    evaluate_prediction_batches,
)

from src.hybrid_monitor import HybridMonitor, compute_hybrid_scores

from src.monitoring_calibration import (
    assign_degradation_labels,
)

from src.reliability_evaluation import (
    compute_warning_metrics,
    compute_shift_loss_correlation,
)


HybridArtifacts = dict[tuple[str, str, str], HybridMonitor]


# ============================================================
# GENERATE TEST SCENARIOS
# ============================================================

def make_test_scenarios(
    test: pd.DataFrame,
    family: str,
    seed: int = PRIMARY_SEED,
) -> list[TrafficBatch]:
    """Generate benign-only and attack-containing batches for one seed."""

    batches = []

    for prevalence in ATTACK_PREVALENCE_LEVELS:

        conditions = (
            ["known"]
            if prevalence == 0
            else ["known", "unseen", "mixed"]
        )

        for condition in conditions:

            generated = make_traffic_batches(
                df=test,
                held_out_family=family,
                prevalence=prevalence,
                condition=condition,
                seed=seed,
            )

            batches.extend(generated)

    expected = (
        1 + 3 * (
            len(ATTACK_PREVALENCE_LEVELS) - 1
        )
    ) * BATCHES_PER_SCENARIO

    assert len(batches) == expected

    ids = [
        item["batch_id"]
        for item in batches
    ]

    assert len(ids) == len(set(ids))

    return batches


# ============================================================
# LOAD FROZEN CALIBRATION ARTIFACTS
# ============================================================

def load_calibration_artifacts() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, HybridArtifacts
]:
    """Load the frozen cutoffs, weights, calibration rows and normalizers."""

    feature_thresholds = pd.read_csv(
        RELIABILITY_CALIBRATION_DIR
        / "feature_monitoring_thresholds.csv"
    )

    prediction_thresholds = pd.read_csv(
        RELIABILITY_CALIBRATION_DIR
        / "prediction_hybrid_thresholds.csv"
    )

    thresholds = pd.concat([
        feature_thresholds,
        prediction_thresholds,
    ], ignore_index=True)

    importance = pd.read_csv(
        RELIABILITY_CALIBRATION_DIR
        / "feature_importance_weights.csv"
    )

    calibration_batches = pd.read_csv(
        RELIABILITY_CALIBRATION_DIR
        / "prediction_hybrid_calibration_batches.csv"
    )

    hybrid_artifacts = joblib.load(
        RELIABILITY_CALIBRATION_DIR
        / "hybrid_normalizers.joblib"
    )

    assert len(thresholds) == 552
    assert len(importance) == 351
    assert len(hybrid_artifacts) == 18

    assert not thresholds.duplicated([
        "held_out_family",
        "model",
        "threshold_method",
        "degradation_target",
        "monitoring_method",
        "warning_strategy",
    ]).any()

    return (
        thresholds,
        importance,
        calibration_batches,
        hybrid_artifacts,
    )


# ============================================================
# GET FROZEN IDS THRESHOLDS
# ============================================================

def get_frozen_ids_thresholds(
    calibration_batches: pd.DataFrame,
    family: str,
    model_name: str,
) -> dict[str, float]:
    """Require one IDS cutoff per policy for the selected family and model."""

    subset = calibration_batches[
        (
            calibration_batches[
                "held_out_family"
            ] == family
        )
        &
        (
            calibration_batches["model"]
            == model_name
        )
    ]

    thresholds = {}

    for method, group in subset.groupby(
        "threshold_method"
    ):

        values = group[
            "ids_threshold"
        ].unique()

        assert len(values) == 1

        thresholds[method] = float(values[0])

    assert set(thresholds) == {
        "max_f1",
        "fpr_5_percent",
    }

    return thresholds


# ============================================================
# MERGE FEATURE AND PREDICTION MONITORING
# ============================================================

def evaluate_test_batches(
    prepared_batches: list[PreparedBatch],
    original_batches: list[TrafficBatch],
    reference: pd.DataFrame,
    family: str,
    model_name: str,
    artifact: ModelArtifact,
    ids_thresholds: dict[str, float],
    importance: pd.DataFrame,
    hybrid_artifacts: HybridArtifacts,
) -> pd.DataFrame:
    """Join shifts by batch and policy before applying frozen normalizers."""

    feature_df = evaluate_model_batches(
        batches=prepared_batches,
        model_name=model_name,
        artifact=artifact,
        thresholds=ids_thresholds,
        importance=importance,
        split="test",
    )

    prediction_df = evaluate_prediction_batches(
        batches=original_batches,
        reference=reference,
        model_name=model_name,
        artifact=artifact,
        thresholds=ids_thresholds,
        split="test",
    )

    merged = feature_df.merge(
        prediction_df,
        on=[
            "batch_id",
            "threshold_method",
            "split",
        ],
        validate="one_to_one",
    )

    assert len(merged) == len(feature_df)
    assert len(merged) == len(prediction_df)

    results = []

    for threshold_method, group in (
        merged.groupby("threshold_method")
    ):

        group = group.copy()

        normalizer = hybrid_artifacts[
            (
                family,
                model_name,
                threshold_method,
            )
        ]

        hybrid = compute_hybrid_scores(
            weighted_ks_scores=group["weighted_ks"],
            prediction_ks_scores=group["prediction_ks"],
            artifact=normalizer,
        )

        for key, values in hybrid.items():

            group[key] = values

        results.append(group)

    return pd.concat(
        results,
        ignore_index=True,
    )


# ============================================================
# ASSIGN FROZEN DEGRADATION LABELS
# ============================================================

def label_test_performance(
    test_results: pd.DataFrame,
    calibration_thresholds: pd.DataFrame,
) -> pd.DataFrame:
    """Compute loss labels from the validation baselines for each IDS policy."""

    groups = []

    for method, group in test_results.groupby(
        "threshold_method"
    ):

        threshold_subset = calibration_thresholds[
            calibration_thresholds[
                "threshold_method"
            ] == method
        ]

        ba = threshold_subset[
            "baseline_balanced_accuracy"
        ].unique()

        fpr = threshold_subset[
            "baseline_fpr"
        ].unique()

        assert len(ba) == 1
        assert len(fpr) == 1

        baseline = {
            "baseline_balanced_accuracy": ba[0],
            "baseline_fpr": fpr[0],
        }

        labeled = assign_degradation_labels(
            group,
            baseline,
        )

        groups.append(labeled)

    return pd.concat(
        groups,
        ignore_index=True,
    )


# ============================================================
# WARNING EVALUATION
# ============================================================

def evaluate_warning_methods(
    test_results: pd.DataFrame,
    calibration_thresholds: pd.DataFrame,
) -> pd.DataFrame:
    """Apply each warning cutoff only where its target is defined."""

    rows = []

    for _, calibration in (
        calibration_thresholds.iterrows()
    ):

        subset = test_results[
            test_results["threshold_method"]
            == calibration["threshold_method"]
        ].copy()

        target = calibration[
            "degradation_target"
        ]

        if target == "balanced_accuracy":

            label_column = "ba_degraded"
            loss_column = "ba_loss"

        else:

            label_column = "fpr_degraded"
            loss_column = "fpr_increase"

        subset = subset[
            subset[label_column].notna()
        ].copy()

        method = calibration[
            "monitoring_method"
        ]

        threshold = calibration[
            "warning_threshold"
        ]

        subset["monitoring_method"] = method

        subset["degradation_target"] = target

        subset["warning_strategy"] = (
            calibration["warning_strategy"]
        )

        subset["monitoring_score"] = (
            subset[method]
        )

        subset["warning_threshold"] = threshold

        subset["degraded"] = (
            subset[label_column].astype(int)
        )

        subset["performance_loss"] = (
            subset[loss_column]
        )

        subset["warning"] = (
            subset["monitoring_score"] >= threshold
        ).astype(int)

        subset["single_class_calibration"] = (
            calibration["single_class_calibration"]
        )

        subset["calibration_method"] = (
            calibration["calibration_method"]
        )

        rows.append(subset)

    return pd.concat(
        rows,
        ignore_index=True,
    )


# ============================================================
# ALWAYS / NEVER WARNING BASELINES
# ============================================================

def add_baselines(warning_results: pd.DataFrame) -> pd.DataFrame:
    """Add one always-warning and one never-warning decision per case."""

    key_columns = [
        "held_out_family",
        "model",
        "threshold_method",
        "degradation_target",
        "warning_strategy",
        "batch_id",
    ]

    base = warning_results.drop_duplicates(
        subset=key_columns
    ).copy()

    baseline_rows = []

    for name, value in [
        ("always_warning", 1),
        ("never_warning", 0),
    ]:

        subset = base.copy()

        subset["monitoring_method"] = name
        subset["monitoring_score"] = float(value)
        subset["warning"] = value
        subset["warning_threshold"] = np.nan
        subset["calibration_method"] = "not_required"
        subset["single_class_calibration"] = np.nan

        baseline_rows.append(subset)

    return pd.concat([
        warning_results,
        *baseline_rows,
    ], ignore_index=True)


# ============================================================
# SUMMARY METRICS
# ============================================================

def summarize_monitoring(
    warning_results: pd.DataFrame,
    scope_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate warning quality and score correlations by evaluation group."""

    base_columns = [
        "held_out_family",
        "model",
        "threshold_method",
        "degradation_target",
        "monitoring_method",
        "warning_strategy",
    ]

    group_columns = (
        base_columns
        + (scope_columns or [])
    )

    rows = []

    for keys, group in warning_results.groupby(
        group_columns
    ):

        metadata = dict(
            zip(group_columns, keys)
        )

        metrics = compute_warning_metrics(
            degraded=group["degraded"],
            warnings=group["warning"],
            monitoring_scores=(
                group["monitoring_score"]
            ),
        )

        # Phases 2 and 3 correlate scores with loss. A positive
        # correlation links larger shifts to greater degradation.
        correlation = (
            compute_shift_loss_correlation(
                group["monitoring_score"],
                group["performance_loss"],
            )
        )

        rows.append({
            **metadata,
            **metrics,
            **correlation,
            "degradation_prevalence": float(
                group["degraded"].mean()
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Apply frozen monitors to the primary seed and summarize warnings."""

    (
        frozen_thresholds,
        all_importance,
        calibration_batches,
        hybrid_artifacts,
    ) = load_calibration_artifacts()

    all_test_results = []
    all_warning_results = []

    for family in HELD_OUT_FAMILIES:

        print("\n" + "=" * 60)
        print("HELD-OUT FAMILY:", family)

        data = load_reliability_data(family)

        reference = make_training_reference(
            data["train"]
        )

        batches = make_test_scenarios(
            data["test"],
            family,
        )

        print("Test batches:", len(batches))

        prepared = prepare_batch_shift_scores(
            batches,
            reference,
            data["features"],
        )

        for name in MODEL_NAMES:

            print("\nModel:", name)

            artifact = joblib.load(
                ROOT_DIR
                / "models"
                / "loafo"
                / family
                / f"{name}.joblib"
            )

            assert artifact["held_out_family"] == family
            assert artifact["features"] == data["features"]

            thresholds = get_frozen_ids_thresholds(
                calibration_batches,
                family,
                name,
            )

            importance = all_importance[
                (
                    all_importance[
                        "held_out_family"
                    ] == family
                )
                &
                (
                    all_importance["model"]
                    == name
                )
            ]

            model_calibration = frozen_thresholds[
                (
                    frozen_thresholds[
                        "held_out_family"
                    ] == family
                )
                &
                (
                    frozen_thresholds["model"]
                    == name
                )
            ]

            test_df = evaluate_test_batches(
                prepared_batches=prepared,
                original_batches=batches,
                reference=reference,
                family=family,
                model_name=name,
                artifact=artifact,
                ids_thresholds=thresholds,
                importance=importance,
                hybrid_artifacts=hybrid_artifacts,
            )

            labeled = label_test_performance(
                test_df,
                model_calibration,
            )

            warnings = evaluate_warning_methods(
                labeled,
                model_calibration,
            )

            all_test_results.append(labeled)
            all_warning_results.append(warnings)

            print(
                "Model-batch evaluations:",
                len(labeled),
            )

    test_results = pd.concat(
        all_test_results,
        ignore_index=True,
    )

    warning_results = pd.concat(
        all_warning_results,
        ignore_index=True,
    )

    warning_results = add_baselines(
        warning_results
    )

    overall_summary = summarize_monitoring(
        warning_results
    )

    condition_summary = summarize_monitoring(
        warning_results,
        scope_columns=["condition"],
    )

    prevalence_summary = summarize_monitoring(
        warning_results,
        scope_columns=["prevalence"],
    )

    detailed_summary = summarize_monitoring(
        warning_results,
        scope_columns=[
            "condition",
            "prevalence",
        ],
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    assert len(test_results) == 4608

    assert not test_results.duplicated([
        "held_out_family",
        "model",
        "threshold_method",
        "batch_id",
    ]).any()

    assert test_results.loc[
        test_results["prevalence"] == 0,
        "ba_degraded",
    ].isna().all()

    assert not (
        (
            warning_results["degradation_target"]
            == "balanced_accuracy"
        )
        &
        (warning_results["prevalence"] == 0)
    ).any()

    for method in ["prediction_ks", "hybrid"]:

        assert test_results[method].between(
            0, 1
        ).all()

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    RELIABILITY_METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "monitoring_test_batches.csv": test_results,

        "monitoring_warning_results.csv": warning_results,

        "monitoring_comparison_summary.csv": overall_summary,

        "monitoring_by_condition.csv": condition_summary,

        "monitoring_by_prevalence.csv": prevalence_summary,

        "monitoring_detailed_summary.csv": detailed_summary,
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            RELIABILITY_METRICS_DIR / filename,
            index=False,
        )

        print(
            f"Saved {filename}: "
            f"{len(frame):,} rows"
        )

    print(
        "\nALL FINAL MONITORING "
        "COMPARISON CHECKS PASSED."
    )


if __name__ == "__main__":
    main()
