import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR


METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "RandomForest",
    "XGBoost",
    "IsolationForest",
]

COLORS = {
    "RandomForest": "#2563EB",
    "XGBoost": "#0D9488",
    "IsolationForest": "#D97706",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save the figure as PNG and PDF, then close it."""

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        fig.savefig(
            FIGURES_DIR / f"{name}.{extension}",
            bbox_inches="tight",
        )

    plt.close(fig)

    print(f"Saved: {name}")


def plot_dataset_distribution() -> None:
    """Compare raw and sampled record counts by traffic family."""

    raw = pd.read_csv(
        METRICS_DIR / "family_summary.csv"
    )

    sampled = pd.read_csv(
        METRICS_DIR / "sampling_summary.csv"
    )

    sampled = (
        sampled.groupby("attack_family")["actual_rows"]
        .sum()
    )

    raw = raw.sort_values(
        "rows",
        ascending=False,
    )

    families = raw["attack_family"]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
    )

    axes[0].barh(
        families,
        raw["rows"],
        color="#2563EB",
    )

    axes[0].set_xscale("log")
    axes[0].set_title("Raw Dataset Distribution")
    axes[0].set_xlabel("Number of Records (Log Scale)")
    axes[0].invert_yaxis()

    axes[1].barh(
        families,
        sampled.reindex(families).values,
        color="#0D9488",
    )

    axes[1].set_title("Sampled Dataset Distribution")
    axes[1].set_xlabel("Number of Records")
    axes[1].invert_yaxis()

    save_figure(fig, "01_dataset_distribution")


def plot_standard_detection() -> None:
    """Compare the three models on the standard detection test set."""

    df = pd.read_csv(
        METRICS_DIR / "standard_detection_results.csv"
    ).set_index("model")

    metrics = [
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc",
    ]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, model in enumerate(MODEL_ORDER):

        ax.bar(
            x + (i - 1) * width,
            df.loc[model, metrics],
            width,
            label=model,
            color=COLORS[model],
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Precision",
        "Recall",
        "F1-score",
        "FPR",
        "ROC-AUC",
    ])

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Metric Value")
    ax.set_title("Standard Detection Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "02_standard_detection")


def plot_known_vs_unseen() -> None:
    """Plot known and held-out recall on matched test records."""

    df = pd.read_csv(
        METRICS_DIR
        / "known_vs_unseen_comparison.csv"
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        sharey=True,
    )

    for ax, family in zip(
        axes,
        ["Mirai", "Recon", "Web"],
    ):

        subset = (
            df[df["attack_family"] == family]
            .set_index("model")
            .reindex(MODEL_ORDER)
        )

        x = np.arange(3)

        ax.bar(
            x - 0.18,
            subset["known_recall"],
            0.36,
            label="Known",
            color="#64748B",
        )

        ax.bar(
            x + 0.18,
            subset["unseen_recall"],
            0.36,
            label="Unseen",
            color="#0D9488",
        )

        ax.set_title(family)
        ax.set_xticks(x)

        ax.set_xticklabels(
            ["RF", "XGBoost", "IF"]
        )

        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Recall")
    axes[0].legend()

    fig.suptitle(
        "Known vs. Unseen Attack Detection"
    )

    save_figure(fig, "03_known_vs_unseen")


def plot_ks_relationship() -> None:
    """Plot extended KS scores against batch balanced accuracy."""

    df = pd.read_csv(
        METRICS_DIR / "ks_extended_batches.csv"
    )

    summary = pd.read_csv(
        METRICS_DIR / "ks_extended_results.csv"
    )

    fig, axes = plt.subplots(
        3, 3,
        figsize=(13, 11),
    )

    for i, family in enumerate(
        ["Mirai", "Recon", "Web"]
    ):

        for j, model in enumerate(MODEL_ORDER):

            ax = axes[i, j]

            subset = df[
                (df["held_out_family"] == family)
                & (df["model"] == model)
            ]

            for condition, color in [
                ("known", "#2563EB"),
                ("unseen", "#D97706"),
            ]:

                group = subset[
                    subset["condition"] == condition
                ]

                ax.scatter(
                    group["ks_score"],
                    group["balanced_accuracy"],
                    label=condition.capitalize(),
                    color=color,
                    alpha=0.7,
                    s=24,
                )

            row = summary[
                (summary["held_out_family"] == family)
                & (summary["model"] == model)
            ].iloc[0]

            ax.axvline(
                row["warning_threshold"],
                color="gray",
                linestyle="--",
            )

            ax.axhline(
                row["degradation_threshold"],
                color="red",
                linestyle="--",
            )

            rho = row["spearman_correlation"]

            ax.set_title(
                f"{family} - {model}\n"
                f"Spearman rho = {rho:.3f}"
            )

            ax.set_xlabel("Mean KS")
            ax.set_ylabel("Balanced Accuracy")
            ax.set_ylim(0, 1)

    axes[0, 0].legend()

    save_figure(fig, "04_ks_performance_relationship")


def plot_warning_performance() -> None:
    """Compare warning metrics for the extended KS experiment."""

    df = pd.read_csv(
        METRICS_DIR / "ks_extended_results.csv"
    )

    labels = [
        f"{family}\n{model}"
        for family, model in zip(
            df["held_out_family"],
            df["model"],
        )
    ]

    x = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(
        x - 0.25,
        df["warning_precision"],
        0.25,
        label="Warning Precision",
        color="#2563EB",
    )

    ax.bar(
        x,
        df["warning_recall"],
        0.25,
        label="Warning Recall",
        color="#0D9488",
    )

    ax.bar(
        x + 0.25,
        df["false_warning_rate"],
        0.25,
        label="False Warning Rate",
        color="#DC2626",
    )

    for i, value in enumerate(
        df["false_warning_rate"]
    ):

        if pd.isna(value):

            ax.text(
                i + 0.25,
                0.03,
                "N/A",
                ha="center",
                fontsize=9,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=30,
        ha="right",
    )

    ax.set_ylim(0, 1.1)
    ax.set_title("Extended KS Warning Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "05_warning_performance")


def plot_low_fpr_comparison() -> None:
    """Compare unseen recall at the two validation-selected thresholds."""

    df = pd.read_csv(
        METRICS_DIR / "low_fpr_results.csv"
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        sharey=True,
    )

    for ax, family in zip(
        axes,
        ["Mirai", "Recon", "Web"],
    ):

        subset = df[
            df["experiment"] == family
        ]

        pivot = subset.pivot(
            index="model",
            columns="threshold_method",
            values="recall",
        ).reindex(MODEL_ORDER)

        x = np.arange(3)

        ax.bar(
            x - 0.18,
            pivot["max_f1"],
            0.36,
            label="Maximum F1",
            color="#2563EB",
        )

        ax.bar(
            x + 0.18,
            pivot["fpr_5_percent"],
            0.36,
            label="Validation FPR ≤ 5%",
            color="#0D9488",
        )

        ax.set_title(family)
        ax.set_xticks(x)

        ax.set_xticklabels(
            ["RF", "XGBoost", "IF"]
        )

        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Unseen Attack Recall")
    axes[0].legend()

    fig.suptitle("Threshold Sensitivity Analysis")

    save_figure(fig, "06_low_fpr_recall")


def plot_validation_test_fpr() -> None:
    """Compare validation and test false positive rates at the 5% target."""

    df = pd.read_csv(
        METRICS_DIR / "low_fpr_results.csv"
    )

    df = df[
        df["threshold_method"] == "fpr_5_percent"
    ].reset_index(drop=True)

    labels = [
        f"{exp}\n{model}"
        for exp, model in zip(
            df["experiment"],
            df["model"],
        )
    ]

    x = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(
        x - 0.18,
        df["validation_fpr"],
        0.36,
        label="Validation FPR",
        color="#2563EB",
    )

    ax.bar(
        x + 0.18,
        df["fpr"],
        0.36,
        label="Test FPR",
        color="#D97706",
    )

    ax.axhline(
        0.05,
        linestyle="--",
        color="red",
        label="Target FPR",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=35,
        ha="right",
    )

    ax.set_ylabel("False Positive Rate")
    ax.set_title("Validation vs. Test False Positive Rate")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "07_validation_test_fpr")


def main() -> None:
    """Generate figures 01 through 07 from saved Phase 1 metrics."""

    plot_dataset_distribution()
    plot_standard_detection()
    plot_known_vs_unseen()
    plot_ks_relationship()
    plot_warning_performance()
    plot_low_fpr_comparison()
    plot_validation_test_fpr()

    print("\nAll figures generated successfully.")


if __name__ == "__main__":
    main()
