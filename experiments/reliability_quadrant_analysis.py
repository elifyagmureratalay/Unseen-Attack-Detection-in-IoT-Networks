"""
Reliability quadrant analysis.

Investigates harmless distribution shifts,
silent failures and detected performance degradation.

Uses frozen validation-calibrated warning thresholds.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.reliability_config import (
    RELIABILITY_METRICS_DIR,
)

from src.reliability_evaluation import safe_divide


QUADRANT_NAMES = {
    "Q1": "stable",
    "Q2": "harmless_shift",
    "Q3": "silent_failure",
    "Q4": "harmful_shift",
}

BASELINE_METHODS = [
    "always_warning",
    "never_warning",
]


# ============================================================
# QUADRANT ASSIGNMENT
# ============================================================

def assign_quadrants(results: pd.DataFrame) -> pd.DataFrame:
    """Classify each batch from its binary degradation and warning labels."""

    df = results.copy()

    valid = (
        df["degraded"].isin([0, 1])
        & df["warning"].isin([0, 1])
    )

    if not valid.all():
        raise ValueError(
            "Invalid warning or degradation labels."
        )

    conditions = [
        (
            (df["warning"] == 0)
            & (df["degraded"] == 0)
        ),
        (
            (df["warning"] == 1)
            & (df["degraded"] == 0)
        ),
        (
            (df["warning"] == 0)
            & (df["degraded"] == 1)
        ),
        (
            (df["warning"] == 1)
            & (df["degraded"] == 1)
        ),
    ]

    df["quadrant"] = np.select(
        conditions,
        ["Q1", "Q2", "Q3", "Q4"],
        default="invalid",
    )

    assert not df["quadrant"].eq(
        "invalid"
    ).any()

    df["quadrant_name"] = (
        df["quadrant"].map(
            QUADRANT_NAMES
        )
    )

    return df


# ============================================================
# SUMMARY
# ============================================================

def summarize_quadrants(
    results: pd.DataFrame,
    scope_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Count each quadrant and compute rates conditional on degradation."""

    group_columns = [
        "held_out_family",
        "model",
        "threshold_method",
        "degradation_target",
        "monitoring_method",
        "warning_strategy",
    ]

    group_columns += (
        scope_columns or []
    )

    rows = []

    for keys, group in results.groupby(
        group_columns
    ):

        metadata = dict(
            zip(group_columns, keys)
        )

        counts = group[
            "quadrant"
        ].value_counts()

        q1 = int(counts.get("Q1", 0))
        q2 = int(counts.get("Q2", 0))
        q3 = int(counts.get("Q3", 0))
        q4 = int(counts.get("Q4", 0))

        total = len(group)

        assert q1 + q2 + q3 + q4 == total

        rows.append({
            **metadata,

            "total_batches": total,

            "stable_batches": q1,

            "harmless_shift_batches": q2,

            "silent_failure_batches": q3,

            "harmful_shift_batches": q4,

            "stable_rate": q1 / total,

            "harmless_shift_rate": q2 / total,

            "silent_failure_rate": q3 / total,

            "harmful_shift_rate": q4 / total,

            # Conditional error rates.

            "non_degraded_batches": q1 + q2,

            "degraded_batches": q3 + q4,

            "conditional_false_warning_rate": (
                safe_divide(
                    q2,
                    q1 + q2,
                )
            ),

            "conditional_silent_failure_rate": (
                safe_divide(
                    q3,
                    q3 + q4,
                )
            ),

            "degradation_detection_rate": (
                safe_divide(
                    q4,
                    q3 + q4,
                )
            ),

            "quadrants_observed": sum(
                count > 0
                for count in [
                    q1, q2, q3, q4
                ]
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Classify and summarize test batches under each warning policy."""

    warnings = pd.read_csv(
        RELIABILITY_METRICS_DIR
        / "monitoring_warning_results.csv"
    )

    # Constant-warning baselines are not shift-based.

    warnings = warnings[
        ~warnings["monitoring_method"].isin(
            BASELINE_METHODS
        )
    ].copy()

    results = assign_quadrants(
        warnings
    )

    overall = summarize_quadrants(
        results
    )

    by_condition = summarize_quadrants(
        results,
        scope_columns=["condition"],
    )

    by_prevalence = summarize_quadrants(
        results,
        scope_columns=["prevalence"],
    )

    detailed = summarize_quadrants(
        results,
        scope_columns=[
            "condition",
            "prevalence",
        ],
    )

    # --------------------------------------------------------
    # CONSISTENCY CHECK
    # --------------------------------------------------------

    existing = pd.read_csv(
        RELIABILITY_METRICS_DIR
        / "monitoring_comparison_summary.csv"
    )

    keys = [
        "held_out_family",
        "model",
        "threshold_method",
        "degradation_target",
        "monitoring_method",
        "warning_strategy",
    ]

    compared = overall.merge(
        existing[
            keys + [
                "warning_tp",
                "warning_tn",
                "warning_fp",
                "warning_fn",
            ]
        ],
        on=keys,
        validate="one_to_one",
    )

    assert len(compared) == len(overall)

    assert (
        compared["stable_batches"]
        == compared["warning_tn"]
    ).all()

    assert (
        compared["harmless_shift_batches"]
        == compared["warning_fp"]
    ).all()

    assert (
        compared["silent_failure_batches"]
        == compared["warning_fn"]
    ).all()

    assert (
        compared["harmful_shift_batches"]
        == compared["warning_tp"]
    ).all()

    assert np.allclose(
        overall["stable_rate"]
        + overall["harmless_shift_rate"]
        + overall["silent_failure_rate"]
        + overall["harmful_shift_rate"],
        1.0,
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    outputs = {
        "reliability_quadrant_batches.csv": results,

        "reliability_quadrant_summary.csv": overall,

        "reliability_quadrant_by_condition.csv": (
            by_condition
        ),

        "reliability_quadrant_by_prevalence.csv": (
            by_prevalence
        ),

        "reliability_quadrant_detailed.csv": detailed,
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

    # --------------------------------------------------------
    # MAIN ANALYSIS
    # --------------------------------------------------------

    subset = overall[
        (
            overall["degradation_target"]
            == "balanced_accuracy"
        )
        &
        (
            overall["threshold_method"]
            == "fpr_5_percent"
        )
        &
        (
            overall["warning_strategy"]
            == "max_warning_f1"
        )
    ]

    columns = [
        "held_out_family",
        "model",
        "monitoring_method",
        "stable_batches",
        "harmless_shift_batches",
        "silent_failure_batches",
        "harmful_shift_batches",
        "conditional_silent_failure_rate",
        "quadrants_observed",
    ]

    print("\n" + "=" * 60)
    print("RELIABILITY QUADRANT RESULTS")
    print("=" * 60)

    print(
        subset[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAll four quadrants observed:")

    print(
        subset[
            subset["quadrants_observed"] == 4
        ][
            [
                "held_out_family",
                "model",
                "monitoring_method",
            ]
        ].to_string(index=False)
    )

    print(
        "\nALL RELIABILITY QUADRANT "
        "CHECKS PASSED."
    )


if __name__ == "__main__":
    main()