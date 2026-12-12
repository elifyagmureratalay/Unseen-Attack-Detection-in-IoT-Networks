"""
Prediction-based and hybrid reliability calibration.

Reuses existing feature-monitoring calibration results.
No unseen attack records are used for calibration.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.reliability_config import (
    HELD_OUT_FAMILIES,
    MODEL_NAMES,
    RELIABILITY_CALIBRATION_DIR,
)

from src.reliability_data import load_reliability_data
from src.train_models import ModelArtifact

from src.batch_generator import TrafficBatch
from src.calibration_batches import (
    make_baseline_batches,
    make_monitor_calibration_batches,
)

from experiments.model_aware_monitoring import (
    make_training_reference,
    calibrate_feature_monitors,
)

from experiments.attack_prevalence_experiment import (
    calibrate_thresholds,
)

from src.prediction_monitor import (
    extract_prediction_signals,
    compute_prediction_shift,
)

from src.hybrid_monitor import (
    fit_hybrid_monitor,
    compute_hybrid_scores,
)


def evaluate_prediction_batches(
    batches: list[TrafficBatch],
    reference: pd.DataFrame,
    model_name: str,
    artifact: ModelArtifact,
    thresholds: dict[str, float],
    split: str,
) -> pd.DataFrame:
    """Compare model outputs with the reference under each IDS cutoff."""

    rows = []

    features = artifact["features"]

    for threshold_method, threshold in (
        thresholds.items()
    ):

        reference_signals = (
            extract_prediction_signals(
                model_name,
                artifact,
                reference[features],
                threshold,
            )
        )

        for item in batches:

            batch_signals = (
                extract_prediction_signals(
                    model_name,
                    artifact,
                    item["data"][features],
                    threshold,
                )
            )

            result = compute_prediction_shift(
                reference_signals,
                batch_signals,
            )

            rows.append({
                "batch_id": item["batch_id"],
                "threshold_method": (
                    threshold_method
                ),
                "split": split,
                **result,
            })

    return pd.DataFrame(rows)


def main() -> None:
    """Fit score normalizers and calibrate prediction and hybrid warnings."""

    feature_results = pd.read_csv(
        RELIABILITY_CALIBRATION_DIR
        / "feature_monitoring_calibration_batches.csv"
    )

    all_results = []
    all_thresholds = []

    hybrid_artifacts = {}

    for family in HELD_OUT_FAMILIES:

        print("\n" + "=" * 60)
        print("HELD-OUT FAMILY:", family)

        data = load_reliability_data(family)

        roles = data["validation_roles"]

        reference = make_training_reference(
            data["train"]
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

            thresholds, _ = calibrate_thresholds(
                name,
                artifact,
                roles["ids_threshold"],
            )

            baseline_prediction = (
                evaluate_prediction_batches(
                    baseline_batches,
                    reference,
                    name,
                    artifact,
                    thresholds,
                    split="baseline",
                )
            )

            calibration_prediction = (
                evaluate_prediction_batches(
                    calibration_batches,
                    reference,
                    name,
                    artifact,
                    thresholds,
                    split="calibration",
                )
            )

            predictions = pd.concat([
                baseline_prediction,
                calibration_prediction,
            ], ignore_index=True)

            feature_subset = feature_results[
                (
                    feature_results[
                        "held_out_family"
                    ] == family
                )
                &
                (
                    feature_results["model"]
                    == name
                )
            ].copy()

            merged = feature_subset.merge(
                predictions,
                on=[
                    "batch_id",
                    "threshold_method",
                    "split",
                ],
                how="inner",
                validate="one_to_one",
            )

            assert len(merged) == len(feature_subset)
            assert len(merged) == len(predictions)

            model_results = []

            for threshold_method, group in (
                merged.groupby("threshold_method")
            ):

                group = group.copy()

                calibration_only = group[
                    group["split"]
                    == "calibration"
                ]

                hybrid_artifact = fit_hybrid_monitor(
                    weighted_ks_scores=(
                        calibration_only[
                            "weighted_ks"
                        ]
                    ),
                    prediction_ks_scores=(
                        calibration_only[
                            "prediction_ks"
                        ]
                    ),
                )

                hybrid_result = compute_hybrid_scores(
                    weighted_ks_scores=(
                        group["weighted_ks"]
                    ),
                    prediction_ks_scores=(
                        group["prediction_ks"]
                    ),
                    artifact=hybrid_artifact,
                )

                for key, values in (
                    hybrid_result.items()
                ):
                    group[key] = values

                hybrid_artifacts[
                    (
                        family,
                        name,
                        threshold_method,
                    )
                ] = hybrid_artifact

                model_results.append(group)

            model_df = pd.concat(
                model_results,
                ignore_index=True,
            )

            baseline_df = model_df[
                model_df["split"] == "baseline"
            ]

            calibration_df = model_df[
                model_df["split"] == "calibration"
            ]

            methods = [
                "prediction_ks",
                "margin_ks",
                "hybrid",
            ]

            if name != "IsolationForest":
                methods.append("confidence_ks")

            labeled, calibrated_thresholds = (
                calibrate_feature_monitors(
                    baseline_df,
                    calibration_df,
                    family,
                    name,
                    monitoring_methods=methods,
                )
            )

            all_results.append(labeled)

            all_thresholds.append(
                calibrated_thresholds
            )

            print(
                calibrated_thresholds[
                    [
                        "threshold_method",
                        "degradation_target",
                        "monitoring_method",
                        "warning_strategy",
                        "warning_f1",
                        "warning_auroc",
                        "false_warning_rate",
                    ]
                ].round(4).to_string(index=False)
            )

    results_df = pd.concat(
        all_results,
        ignore_index=True,
    )

    thresholds_df = pd.concat(
        all_thresholds,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    assert len(results_df) == 1494

    assert len(thresholds_df) == 264

    assert len(hybrid_artifacts) == 18

    assert results_df[
        "unseen_attack_count"
    ].eq(0).all()

    assert results_df["prediction_ks"].between(
        0, 1
    ).all()

    assert results_df["hybrid"].between(
        0, 1
    ).all()

    assert not thresholds_df.duplicated([
        "held_out_family",
        "model",
        "threshold_method",
        "degradation_target",
        "monitoring_method",
        "warning_strategy",
    ]).any()

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results_df.to_csv(
        RELIABILITY_CALIBRATION_DIR
        / "prediction_hybrid_calibration_batches.csv",
        index=False,
    )

    thresholds_df.to_csv(
        RELIABILITY_CALIBRATION_DIR
        / "prediction_hybrid_thresholds.csv",
        index=False,
    )

    joblib.dump(
        hybrid_artifacts,
        RELIABILITY_CALIBRATION_DIR
        / "hybrid_normalizers.joblib",
    )

    print("\n" + "=" * 60)

    print("Calibration rows:",
          len(results_df))

    print("Threshold rows:",
          len(thresholds_df))

    print("Hybrid artifacts:",
          len(hybrid_artifacts))

    print(
        "\nALL PREDICTION AND HYBRID "
        "CALIBRATION CHECKS PASSED."
    )


if __name__ == "__main__":
    main()
