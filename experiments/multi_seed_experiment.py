"""Vary only test batch sampling with models and calibration held fixed.

On a seed-42 mismatch, save the completed runs under
results/reliability/metrics/reproducibility_diagnostics/ and deliberately
raise AssertionError. The recorded run differed in Recon RandomForest
margin_ks Spearman correlations by up to 0.000103. After confirming this
specific case, run experiments/finalize_multiseed_results.py to verify
warning decisions and write the finalized multiseed_*.csv tables.
A clean run writes the tables directly. Never reuse stale diagnostics.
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
    RANDOM_SEEDS,
    PRIMARY_SEED,
    RELIABILITY_METRICS_DIR,
)

from src.reliability_data import load_reliability_data

from experiments.model_aware_monitoring import (
    make_training_reference,
    prepare_batch_shift_scores,
)

from experiments.monitoring_comparison import (
    make_test_scenarios,
    load_calibration_artifacts,
    get_frozen_ids_thresholds,
    evaluate_test_batches,
    label_test_performance,
    evaluate_warning_methods,
    add_baselines,
    summarize_monitoring,
)


# ============================================================
# STATISTICAL AGGREGATION
# ============================================================

STATISTICAL_METRICS = [
    "warning_precision",
    "warning_recall",
    "warning_f1",
    "false_warning_rate",
    "warning_auroc",
    "warning_average_precision",
    "spearman_correlation",
    "degradation_prevalence",
]


def summarize_across_seeds(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize each metric over the seeds where that metric is defined."""

    group_columns = [
        "held_out_family",
        "model",
        "threshold_method",
        "degradation_target",
        "monitoring_method",
        "warning_strategy",
    ]

    rows = []

    for keys, group in results.groupby(
        group_columns
    ):

        row = dict(
            zip(group_columns, keys)
        )

        row["total_seeds"] = (
            group["seed"].nunique()
        )

        for metric in STATISTICAL_METRICS:

            values = group[
                metric
            ].dropna().to_numpy()

            n = len(values)

            row[f"{metric}_valid_seeds"] = n

            row[f"{metric}_mean"] = (
                float(np.mean(values))
                if n > 0
                else np.nan
            )

            row[f"{metric}_std"] = (
                float(np.std(values, ddof=1))
                if n > 1
                else np.nan
            )

            row[f"{metric}_median"] = (
                float(np.median(values))
                if n > 0
                else np.nan
            )

            row[f"{metric}_min"] = (
                float(np.min(values))
                if n > 0
                else np.nan
            )

            row[f"{metric}_max"] = (
                float(np.max(values))
                if n > 0
                else np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# MULTI-SEED EXPERIMENT
# ============================================================

def main() -> None:
    """Evaluate fixed monitors across seeds and check the primary run."""

    (
        frozen_thresholds,
        all_importance,
        calibration_batches,
        hybrid_artifacts,
    ) = load_calibration_artifacts()

    all_summaries = []
    all_condition_summaries = []
    all_prevalence_summaries = []
    all_detection_results = []

    for family in HELD_OUT_FAMILIES:

        print("\n" + "=" * 60)
        print("HELD-OUT FAMILY:", family)

        # Validation partitions stay fixed across seeds.

        data = load_reliability_data(
            family,
            seed=PRIMARY_SEED,
        )

        reference = make_training_reference(
            data["train"],
            seed=PRIMARY_SEED,
        )

        artifacts = {}

        for name in MODEL_NAMES:

            artifacts[name] = joblib.load(
                ROOT_DIR
                / "models"
                / "loafo"
                / family
                / f"{name}.joblib"
            )

            assert (
                artifacts[name]["held_out_family"]
                == family
            )

            assert (
                artifacts[name]["features"]
                == data["features"]
            )

        for seed in RANDOM_SEEDS:

            print("\nRandom seed:", seed)

            batches = make_test_scenarios(
                data["test"],
                family,
                seed=seed,
            )

            prepared = prepare_batch_shift_scores(
                batches,
                reference,
                data["features"],
            )

            assert len(batches) == 256

            seed_warnings = []

            for name in MODEL_NAMES:

                print("Model:", name)

                artifact = artifacts[name]

                ids_thresholds = (
                    get_frozen_ids_thresholds(
                        calibration_batches,
                        family,
                        name,
                    )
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

                model_calibration = (
                    frozen_thresholds[
                        (
                            frozen_thresholds[
                                "held_out_family"
                            ] == family
                        )
                        &
                        (
                            frozen_thresholds[
                                "model"
                            ] == name
                        )
                    ]
                )

                test_results = evaluate_test_batches(
                    prepared_batches=prepared,
                    original_batches=batches,
                    reference=reference,
                    family=family,
                    model_name=name,
                    artifact=artifact,
                    ids_thresholds=ids_thresholds,
                    importance=importance,
                    hybrid_artifacts=hybrid_artifacts,
                )

                labeled = label_test_performance(
                    test_results,
                    model_calibration,
                )

                warnings = evaluate_warning_methods(
                    labeled,
                    model_calibration,
                )

                labeled["seed"] = seed
                warnings["seed"] = seed

                assert len(labeled) == 512

                all_detection_results.append(
                    labeled
                )

                seed_warnings.append(warnings)

            warnings_df = pd.concat(
                seed_warnings,
                ignore_index=True,
            )

            warnings_df = add_baselines(
                warnings_df
            )

            summary = summarize_monitoring(
                warnings_df
            )

            summary["seed"] = seed

            condition_summary = (
                summarize_monitoring(
                    warnings_df,
                    scope_columns=["condition"],
                )
            )

            condition_summary["seed"] = seed

            prevalence_summary = (
                summarize_monitoring(
                    warnings_df,
                    scope_columns=["prevalence"],
                )
            )

            prevalence_summary["seed"] = seed

            all_summaries.append(summary)

            all_condition_summaries.append(
                condition_summary
            )

            all_prevalence_summaries.append(
                prevalence_summary
            )

    # --------------------------------------------------------
    # COMBINE
    # --------------------------------------------------------

    seed_results = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    detection_results = pd.concat(
        all_detection_results,
        ignore_index=True,
    )

    condition_results = pd.concat(
        all_condition_summaries,
        ignore_index=True,
    )

    prevalence_results = pd.concat(
        all_prevalence_summaries,
        ignore_index=True,
    )

    statistics = summarize_across_seeds(
        seed_results
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    assert (
        len(detection_results)
        == 4608 * len(RANDOM_SEEDS)
    )

    assert (
        set(seed_results["seed"])
        == set(RANDOM_SEEDS)
    )

    assert (
        statistics["total_seeds"]
        == len(RANDOM_SEEDS)
    ).all()

    # Reproduce the original seed-42 experiment.

    original = pd.read_csv(
        RELIABILITY_METRICS_DIR
        / "monitoring_comparison_summary.csv"
    )

    primary = seed_results[
        seed_results["seed"] == PRIMARY_SEED
    ]

    keys = [
        "held_out_family",
        "model",
        "threshold_method",
        "degradation_target",
        "monitoring_method",
        "warning_strategy",
    ]

    compared = original.merge(
        primary,
        on=keys,
        suffixes=("_original", "_repeated"),
        validate="one_to_one",
    )

    assert len(compared) == len(original)
    assert len(compared) == len(primary)

    failed_metrics = []
    for metric in STATISTICAL_METRICS:

        original_values = compared[
            f"{metric}_original"
        ].to_numpy(dtype=float)

        repeated_values = compared[
            f"{metric}_repeated"
        ].to_numpy(dtype=float)

        matches = np.isclose(
            original_values,
            repeated_values,
            equal_nan=True,
        )

        if not matches.all():

            failed_metrics.append(metric)

            mismatches = compared.loc[
                ~matches,
                keys + [
                    f"{metric}_original",
                    f"{metric}_repeated",
                ],
            ].copy()

            mismatches["absolute_difference"] = (
                mismatches[f"{metric}_original"]
                - mismatches[f"{metric}_repeated"]
            ).abs()

            print("\nREPRODUCIBILITY MISMATCH:", metric)

            print(
                mismatches.to_string(index=False)
            )

            print(
                "\nMaximum absolute difference:",
                mismatches["absolute_difference"].max(),
            )

        else:

            print(f"[OK] Reproducibility: {metric}")


    if failed_metrics:

        # Preserve completed runs for diagnosis.
        # Do not overwrite validated experiment results.

        diagnostic_dir = (
            RELIABILITY_METRICS_DIR
            / "reproducibility_diagnostics"
        )

        diagnostic_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        compared.to_csv(
            diagnostic_dir / "seed42_comparison.csv",
            index=False,
        )

        seed_results.to_csv(
            diagnostic_dir / "multiseed_monitoring_results.csv",
            index=False,
        )

        detection_results.to_csv(
            diagnostic_dir / "multiseed_detection_results.csv",
            index=False,
        )

        raise AssertionError(
            f"Reproducibility mismatches: {failed_metrics}"
        )

    print(
        "\nOriginal seed-42 results reproduced."
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    outputs = {
        "multiseed_monitoring_results.csv": (
            seed_results
        ),

        "multiseed_detection_results.csv": (
            detection_results
        ),

        "multiseed_monitoring_statistics.csv": (
            statistics
        ),

        "multiseed_by_condition.csv": (
            condition_results
        ),

        "multiseed_by_prevalence.csv": (
            prevalence_results
        ),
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
        "\nALL MULTI-SEED EXPERIMENT "
        "CHECKS PASSED."
    )


if __name__ == "__main__":
    main()
