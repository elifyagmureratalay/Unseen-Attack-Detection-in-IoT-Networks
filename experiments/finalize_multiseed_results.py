"""
Finalize completed multi-seed experiments.

Preserves and documents the observed numerical
reproducibility discrepancy without changing
models, thresholds or degradation criteria.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.reliability_config import (
    RANDOM_SEEDS,
    PRIMARY_SEED,
    RELIABILITY_METRICS_DIR,
)

from experiments.multi_seed_experiment import (
    summarize_across_seeds,
    STATISTICAL_METRICS,
)

from experiments.monitoring_comparison import (
    load_calibration_artifacts,
    evaluate_warning_methods,
    add_baselines,
    summarize_monitoring,
)


KEYS = [
    "held_out_family",
    "model",
    "threshold_method",
    "degradation_target",
    "monitoring_method",
    "warning_strategy",
]


def main() -> None:
    """Verify the diagnosed seed-42 mismatch before writing final tables."""

    diagnostic_dir = (
        RELIABILITY_METRICS_DIR
        / "reproducibility_diagnostics"
    )

    seed_results = pd.read_csv(
        diagnostic_dir
        / "multiseed_monitoring_results.csv"
    )

    detection_results = pd.read_csv(
        diagnostic_dir
        / "multiseed_detection_results.csv"
    )

    original_batches = pd.read_csv(
        RELIABILITY_METRICS_DIR
        / "monitoring_test_batches.csv"
    )

    original_summary = pd.read_csv(
        RELIABILITY_METRICS_DIR
        / "monitoring_comparison_summary.csv"
    )

    # --------------------------------------------------------
    # VERIFY COMPLETED EXPERIMENTS
    # --------------------------------------------------------

    assert len(detection_results) == 23040

    assert set(seed_results["seed"]) == set(
        RANDOM_SEEDS
    )

    repeated_batches = detection_results[
        detection_results["seed"] == PRIMARY_SEED
    ]

    batch_keys = [
        "held_out_family",
        "model",
        "threshold_method",
        "batch_id",
    ]

    paired = original_batches.merge(
        repeated_batches,
        on=batch_keys,
        suffixes=("_original", "_repeated"),
        validate="one_to_one",
    )

    assert len(paired) == 4608

    exact_metrics = [
        "tp",
        "tn",
        "fp",
        "fn",
        "ba_degraded",
        "fpr_degraded",
    ]

    for metric in exact_metrics:

        assert np.allclose(
            paired[f"{metric}_original"],
            paired[f"{metric}_repeated"],
            atol=0,
            rtol=0,
            equal_nan=True,
        ), f"Unexpected batch mismatch: {metric}"

    print("[OK] All batch-level detection checks.")

    # --------------------------------------------------------
    # DOCUMENT REPRODUCIBILITY DIFFERENCE
    # --------------------------------------------------------

    primary = seed_results[
        seed_results["seed"] == PRIMARY_SEED
    ]

    comparison = original_summary.merge(
        primary,
        on=KEYS,
        suffixes=("_original", "_repeated"),
        validate="one_to_one",
    )

    assert len(comparison) == len(original_summary)
    assert len(comparison) == len(primary)

    for metric in STATISTICAL_METRICS:

        if metric == "spearman_correlation":
            continue

        assert np.allclose(
            comparison[f"{metric}_original"],
            comparison[f"{metric}_repeated"],
            equal_nan=True,
        ), f"Unexpected mismatch: {metric}"

    original_rho = comparison[
        "spearman_correlation_original"
    ]

    repeated_rho = comparison[
        "spearman_correlation_repeated"
    ]

    changed = ~np.isclose(
        original_rho,
        repeated_rho,
        equal_nan=True,
    )

    discrepancies = comparison.loc[
        changed,
        KEYS + [
            "spearman_correlation_original",
            "spearman_correlation_repeated",
        ],
    ].copy()

    discrepancies["absolute_difference"] = (
        discrepancies["spearman_correlation_original"]
        - discrepancies["spearman_correlation_repeated"]
    ).abs()

    # Only accept the specifically diagnosed discrepancy.

    assert len(discrepancies) == 4

    assert discrepancies[
        "held_out_family"
    ].eq("Recon").all()

    assert discrepancies[
        "model"
    ].eq("RandomForest").all()

    assert discrepancies[
        "monitoring_method"
    ].eq("margin_ks").all()

    assert discrepancies[
        "threshold_method"
    ].eq("max_f1").all()

    print("\nDocumented numerical discrepancies:")

    print(
        discrepancies.to_string(index=False)
    )

    # --------------------------------------------------------
    # RECONSTRUCT CONDITION AND PREVALENCE RESULTS
    # --------------------------------------------------------

    frozen_thresholds, _, _, _ = (
        load_calibration_artifacts()
    )

    condition_summaries = []
    prevalence_summaries = []
    reconstructed_summaries = []
    primary_warnings = []

    for keys, group in detection_results.groupby([
        "seed",
        "held_out_family",
        "model",
    ]):

        seed, family, model = keys

        calibration = frozen_thresholds[
            (
                frozen_thresholds["held_out_family"]
                == family
            )
            &
            (
                frozen_thresholds["model"]
                == model
            )
        ]

        warnings = evaluate_warning_methods(
            group,
            calibration,
        )

        warnings = add_baselines(warnings)

        overall = summarize_monitoring(
            warnings
        )

        by_condition = summarize_monitoring(
            warnings,
            scope_columns=["condition"],
        )

        by_prevalence = summarize_monitoring(
            warnings,
            scope_columns=["prevalence"],
        )

        overall["seed"] = seed
        by_condition["seed"] = seed
        by_prevalence["seed"] = seed

        reconstructed_summaries.append(overall)
        condition_summaries.append(by_condition)
        prevalence_summaries.append(by_prevalence)

        if seed == PRIMARY_SEED:
            primary_warnings.append(warnings)

    reconstructed = pd.concat(
        reconstructed_summaries,
        ignore_index=True,
    )

    check = seed_results.merge(
        reconstructed,
        on=KEYS + ["seed"],
        suffixes=("_saved", "_reconstructed"),
        validate="one_to_one",
    )

    assert len(check) == len(seed_results)
    assert len(check) == len(reconstructed)

    for metric in STATISTICAL_METRICS:

        assert np.allclose(
            check[f"{metric}_saved"],
            check[f"{metric}_reconstructed"],
            equal_nan=True,
        ), f"Reconstruction mismatch: {metric}"

    print("\n[OK] Reconstructed seed summaries.")

    # Verify individual seed-42 warning decisions.

    original_warnings = pd.read_csv(
        RELIABILITY_METRICS_DIR
        / "monitoring_warning_results.csv"
    )

    repeated_warnings = pd.concat(
        primary_warnings,
        ignore_index=True,
    )

    warning_keys = KEYS + ["batch_id"]

    warning_check = original_warnings.merge(
        repeated_warnings,
        on=warning_keys,
        suffixes=("_original", "_repeated"),
        validate="one_to_one",
    )

    assert len(warning_check) == len(original_warnings)
    assert len(warning_check) == len(repeated_warnings)

    assert (
        warning_check["warning_original"]
        == warning_check["warning_repeated"]
    ).all()

    print("[OK] Seed-42 warning decisions.")

    # --------------------------------------------------------
    # STATISTICAL AGGREGATION
    # --------------------------------------------------------

    statistics = summarize_across_seeds(
        seed_results
    )

    assert statistics["total_seeds"].eq(
        len(RANDOM_SEEDS)
    ).all()

    outputs = {
        "multiseed_monitoring_results.csv":
            seed_results,

        "multiseed_detection_results.csv":
            detection_results,

        "multiseed_monitoring_statistics.csv":
            statistics,

        "multiseed_by_condition.csv":
            pd.concat(
                condition_summaries,
                ignore_index=True,
            ),

        "multiseed_by_prevalence.csv":
            pd.concat(
                prevalence_summaries,
                ignore_index=True,
            ),

        "multiseed_numerical_discrepancies.csv":
            discrepancies,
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
        "\nMULTI-SEED RESULTS FINALIZED "
        "WITH DOCUMENTED NUMERICAL DISCREPANCIES."
    )


if __name__ == "__main__":
    main()