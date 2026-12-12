"""
Paired comparison of reliability monitoring methods.

Uncertainty estimates describe Monte Carlo batch
sampling variability conditional on the fixed dataset
and trained models. They do not estimate uncertainty
across independent datasets.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from scipy.stats import t

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.reliability_config import (
    RELIABILITY_METRICS_DIR,
    RANDOM_SEEDS,
)


PAIRWISE_COMPARISONS = [
    ("mean_ks", "legacy_mean_ks"),
    ("max_ks", "mean_ks"),
    ("weighted_ks", "mean_ks"),
    ("prediction_ks", "mean_ks"),
    ("hybrid", "mean_ks"),
    ("hybrid", "weighted_ks"),
    ("hybrid", "prediction_ks"),
    ("hybrid", "legacy_mean_ks"),
    ("confidence_ks", "prediction_ks"),
    ("margin_ks", "prediction_ks"),
    ("hybrid", "always_warning"),
]


METRICS = [
    "warning_auroc",
    "warning_average_precision",
    "warning_f1",
    "warning_recall",
    "warning_precision",
    "false_warning_rate",
    "spearman_correlation",
]


CONTEXT_COLUMNS = [
    "held_out_family",
    "model",
    "threshold_method",
    "degradation_target",
    "warning_strategy",
]


def summarize_differences(differences: ArrayLike) -> dict[str, int | float]:
    """Summarize finite differences with a t interval for three or more seeds."""

    values = np.asarray(
        differences,
        dtype=float,
    )

    values = values[np.isfinite(values)]

    n = len(values)

    if n == 0:

        return {
            "valid_seeds": 0,
            "mean_difference": np.nan,
            "std_difference": np.nan,
            "median_difference": np.nan,
            "min_difference": np.nan,
            "max_difference": np.nan,
            "mc_ci_lower": np.nan,
            "mc_ci_upper": np.nan,
            "positive_seeds": 0,
            "negative_seeds": 0,
            "tied_seeds": 0,
        }

    mean = float(np.mean(values))

    std = (
        float(np.std(values, ddof=1))
        if n > 1
        else np.nan
    )

    lower = np.nan
    upper = np.nan

    # Approximate conditional Monte Carlo interval.
    # Not an independent-dataset confidence interval.

    if n >= 3:

        critical = t.ppf(0.975, df=n - 1)

        margin = critical * std / np.sqrt(n)

        lower = mean - margin
        upper = mean + margin

    tied = np.isclose(
        values,
        0,
        atol=1e-12,
        rtol=0,
    )

    return {
        "valid_seeds": n,
        "mean_difference": mean,
        "std_difference": std,
        "median_difference": float(
            np.median(values)
        ),
        "min_difference": float(
            np.min(values)
        ),
        "max_difference": float(
            np.max(values)
        ),
        "mc_ci_lower": lower,
        "mc_ci_upper": upper,
        "positive_seeds": int(
            ((values > 0) & ~tied).sum()
        ),
        "negative_seeds": int(
            ((values < 0) & ~tied).sum()
        ),
        "tied_seeds": int(tied.sum()),
    }


def main() -> None:
    """Compare monitors within matched seed and evaluation contexts."""

    data = pd.read_csv(
        RELIABILITY_METRICS_DIR
        / "multiseed_monitoring_results.csv"
    )

    rows = []
    seed_differences = []

    for keys, group in data.groupby(
        CONTEXT_COLUMNS
    ):

        metadata = dict(
            zip(CONTEXT_COLUMNS, keys)
        )

        available_methods = set(
            group["monitoring_method"]
        )

        for method_a, method_b in (
            PAIRWISE_COMPARISONS
        ):

            if not {
                method_a,
                method_b,
            }.issubset(available_methods):

                continue

            a = group[
                group["monitoring_method"]
                == method_a
            ]

            b = group[
                group["monitoring_method"]
                == method_b
            ]

            paired = a.merge(
                b,
                on="seed",
                suffixes=("_a", "_b"),
                validate="one_to_one",
            )

            assert len(paired) == len(
                RANDOM_SEEDS
            )

            for metric in METRICS:

                differences = (
                    paired[f"{metric}_a"]
                    - paired[f"{metric}_b"]
                )

                # Positive improvement should
                # always mean better performance.

                if metric == "false_warning_rate":

                    differences = -differences

                result = summarize_differences(
                    differences
                )

                rows.append({
                    **metadata,
                    "method_a": method_a,
                    "method_b": method_b,
                    "metric": metric,
                    **result,
                })

                for seed, difference in zip(
                    paired["seed"],
                    differences,
                ):

                    seed_differences.append({
                        **metadata,
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,
                        "seed": seed,
                        "improvement": difference,
                    })

    summary = pd.DataFrame(rows)

    differences_df = pd.DataFrame(
        seed_differences
    )

    assert (
        summary["positive_seeds"]
        + summary["negative_seeds"]
        + summary["tied_seeds"]
        == summary["valid_seeds"]
    ).all()

    assert summary["valid_seeds"].between(
        0,
        len(RANDOM_SEEDS),
    ).all()

    summary.to_csv(
        RELIABILITY_METRICS_DIR
        / "paired_monitoring_comparison.csv",
        index=False,
    )

    differences_df.to_csv(
        RELIABILITY_METRICS_DIR
        / "paired_seed_differences.csv",
        index=False,
    )

    subset = summary[
        (
            summary["degradation_target"]
            == "balanced_accuracy"
        )
        & (
            summary["threshold_method"]
            == "fpr_5_percent"
        )
        & (
            summary["warning_strategy"]
            == "max_warning_f1"
        )
        & (
            summary["metric"]
            == "warning_auroc"
        )
        & (
            summary["method_a"]
            == "hybrid"
        )
    ]

    columns = [
        "held_out_family",
        "model",
        "method_a",
        "method_b",
        "mean_difference",
        "std_difference",
        "mc_ci_lower",
        "mc_ci_upper",
        "positive_seeds",
        "negative_seeds",
        "valid_seeds",
    ]

    print("\nPAIRED HYBRID AUROC COMPARISON")

    print(
        subset[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nSummary rows:", len(summary))

    print(
        "Paired seed difference rows:",
        len(differences_df),
    )

    print(
        "\nALL PAIRED STATISTICAL "
        "CHECKS PASSED."
    )


if __name__ == "__main__":
    main()