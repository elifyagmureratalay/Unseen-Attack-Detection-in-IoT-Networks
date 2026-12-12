"""
Academic figures for extended IDS reliability experiments.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reliability_config import (
    RELIABILITY_METRICS_DIR,
    RELIABILITY_FIGURES_DIR,
)


FAMILIES = ["Mirai", "Recon", "Web"]

MODELS = [
    "RandomForest",
    "XGBoost",
    "IsolationForest",
]

MODEL_LABELS = {
    "RandomForest": "RF",
    "XGBoost": "XGB",
    "IsolationForest": "IF",
}

METHODS = [
    "legacy_mean_ks",
    "mean_ks",
    "max_ks",
    "weighted_ks",
    "prediction_ks",
    "confidence_ks",
    "margin_ks",
    "hybrid",
]

METHOD_LABELS = {
    "legacy_mean_ks": "Legacy KS",
    "mean_ks": "Mean KS",
    "max_ks": "Max KS",
    "weighted_ks": "Weighted KS",
    "prediction_ks": "Prediction KS",
    "confidence_ks": "Confidence KS",
    "margin_ks": "Margin KS",
    "hybrid": "Hybrid",
}

COLORS = {
    "RandomForest": "#356AA0",
    "XGBoost": "#DD8452",
    "IsolationForest": "#3B9D84",
}


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_results(filename: str) -> pd.DataFrame:
    """Read a CSV from the reliability metrics directory."""

    return pd.read_csv(
        RELIABILITY_METRICS_DIR / filename
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save the reliability figure as PNG and PDF, then close it."""

    RELIABILITY_FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for extension in ["png", "pdf"]:

        fig.savefig(
            RELIABILITY_FIGURES_DIR
            / f"{name}.{extension}",
            bbox_inches="tight",
            dpi=300,
        )

    plt.close(fig)

    print("Saved:", name)


def primary_monitoring_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Select balanced accuracy loss, 5% IDS FPR and maximum warning F1."""

    return df[
        (
            df["degradation_target"]
            == "balanced_accuracy"
        )
        & (
            df["threshold_method"]
            == "fpr_5_percent"
        )
        & (
            df["warning_strategy"]
            == "max_warning_f1"
        )
    ].copy()


# ============================================================
# FIGURE 08: PREVALENCE VS PERFORMANCE
# ============================================================

def plot_prevalence_performance() -> None:
    """Plot pooled F1 and balanced accuracy at positive attack prevalences."""

    df = read_results(
        "prevalence_summary.csv"
    )

    df = df[
        (df["threshold_method"] == "fpr_5_percent")
        & (df["prevalence"] > 0)
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 3.8),
        sharey=True,
    )

    for ax, family in zip(axes, FAMILIES):

        for model in MODELS:

            subset = df[
                (df["held_out_family"] == family)
                & (df["model"] == model)
            ].sort_values("prevalence")

            x = subset["prevalence"] * 100

            ax.plot(
                x,
                subset["pooled_f1"],
                color=COLORS[model],
                marker="o",
                label=MODEL_LABELS[model] + " F1",
            )

            ax.plot(
                x,
                subset["pooled_balanced_accuracy"],
                color=COLORS[model],
                linestyle="--",
                marker="s",
                label=MODEL_LABELS[model] + " BA",
            )

        ax.set_title(family)
        ax.set_xlabel("Attack prevalence (%)")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Detection performance")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )

    fig.tight_layout(rect=[0, 0.15, 1, 1])

    save_figure(
        fig,
        "08_prevalence_detection_performance",
    )


# ============================================================
# FIGURE 09: UNSEEN RECALL
# ============================================================

def plot_unseen_recall() -> None:
    """Compare pooled unseen recall at 10% prevalence and a 5% FPR target."""

    df = read_results(
        "prevalence_summary.csv"
    )

    df = df[
        (df["threshold_method"] == "fpr_5_percent")
        & np.isclose(df["prevalence"], 0.10)
    ]

    fig, ax = plt.subplots(
        figsize=(7, 4),
    )

    x = np.arange(len(FAMILIES))
    width = 0.24

    for i, model in enumerate(MODELS):

        values = (
            df[df["model"] == model]
            .set_index("held_out_family")
            .reindex(FAMILIES)["pooled_recall"]
        )

        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=MODEL_LABELS[model],
            color=COLORS[model],
        )

    ax.set_xticks(x, FAMILIES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Unseen attack recall")
    ax.set_xlabel("Held-out attack family")

    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "09_low_fpr_unseen_recall",
    )


# ============================================================
# HEATMAP UTILITIES
# ============================================================

def monitoring_matrix(
    df: pd.DataFrame, metric: str
) -> tuple[np.ndarray, list[str]]:
    """Align a metric by family, model and monitor and return row labels."""

    contexts = [
        (family, model)
        for family in FAMILIES
        for model in MODELS
    ]

    matrix = df.pivot(
        index=[
            "held_out_family",
            "model",
        ],
        columns="monitoring_method",
        values=metric,
    ).reindex(
        index=pd.MultiIndex.from_tuples(
            contexts,
            names=[
                "held_out_family",
                "model",
            ],
        ),
        columns=METHODS,
    )

    labels = [
        f"{family} - {MODEL_LABELS[model]}"
        for family, model in contexts
    ]

    return matrix.to_numpy(), labels


def plot_heatmap(
    matrix: np.ndarray,
    labels: list[str],
    colorbar_label: str,
    filename: str,
    cmap: str,
) -> None:
    """Plot a unit-scale metric matrix, marking undefined entries as N/A."""

    fig, ax = plt.subplots(
        figsize=(10, 5),
    )

    color_map = plt.get_cmap(cmap).copy()

    color_map.set_bad("#dddddd")

    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        vmin=0,
        vmax=1,
        cmap=color_map,
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(len(METHODS)),
        [METHOD_LABELS[m] for m in METHODS],
        rotation=40,
        ha="right",
    )

    ax.set_yticks(
        np.arange(len(labels)),
        labels,
    )

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            value = matrix[i, j]

            label = (
                f"{value:.2f}"
                if np.isfinite(value)
                else "N/A"
            )

            ax.text(
                j, i,
                label,
                ha="center",
                va="center",
                color="black",
                fontsize=8,
                bbox={
                    "facecolor": "white",
                    "alpha": 0.65,
                    "edgecolor": "none",
                    "pad": 1,
                },
            )

    fig.colorbar(
        image,
        ax=ax,
        label=colorbar_label,
    )

    fig.tight_layout()

    save_figure(fig, filename)


# ============================================================
# FIGURES 10 AND 11: MONITORING HEATMAPS
# ============================================================

def plot_monitoring_heatmaps() -> None:
    """Plot mean warning AUROC and false warning rates across seeds."""

    df = primary_monitoring_subset(
        read_results(
            "multiseed_monitoring_statistics.csv"
        )
    )

    matrix, labels = monitoring_matrix(
        df,
        "warning_auroc_mean",
    )

    plot_heatmap(
        matrix,
        labels,
        "Mean AUROC",
        "10_multiseed_monitoring_auroc",
        "YlGnBu",
    )

    matrix, labels = monitoring_matrix(
        df,
        "false_warning_rate_mean",
    )

    plot_heatmap(
        matrix,
        labels,
        "Mean false warning rate",
        "11_multiseed_false_warning_rate",
        "YlOrRd",
    )


# ============================================================
# FIGURE 12: RELIABILITY QUADRANTS
# ============================================================

def plot_reliability_quadrants() -> None:
    """Show the four batch outcomes for XGBoost with Web held out."""

    df = primary_monitoring_subset(
        read_results(
            "reliability_quadrant_summary.csv"
        )
    )

    subset = df[
        (df["held_out_family"] == "Web")
        & (df["model"] == "XGBoost")
    ].set_index(
        "monitoring_method"
    ).reindex(METHODS)

    quadrants = [
        ("stable_rate", "Stable", "#3B9D84"),
        ("harmless_shift_rate", "Harmless shift", "#E5B55A"),
        ("silent_failure_rate", "Silent failure", "#C95656"),
        ("harmful_shift_rate", "Detected degradation", "#356AA0"),
    ]

    fig, ax = plt.subplots(
        figsize=(9, 4),
    )

    x = np.arange(len(subset))

    bottom = np.zeros(len(subset))

    for column, label, color in quadrants:

        values = subset[column].to_numpy()

        ax.bar(
            x,
            values,
            bottom=bottom,
            label=label,
            color=color,
        )

        bottom += values

    ax.set_xticks(
        x,
        [METHOD_LABELS[m] for m in METHODS],
        rotation=35,
        ha="right",
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Proportion of test batches")
    ax.set_title("Web - XGBoost")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=2,
        frameon=False,
    )

    save_figure(
        fig,
        "12_reliability_quadrants",
    )


# ============================================================
# FIGURE 13: MULTI-SEED VARIABILITY
# ============================================================

def plot_multiseed_variability() -> None:
    """Plot mean warning AUROC with standard deviations across seeds."""

    df = primary_monitoring_subset(
        read_results(
            "multiseed_monitoring_statistics.csv"
        )
    )

    methods = [
        "legacy_mean_ks",
        "mean_ks",
        "max_ks",
        "weighted_ks",
        "prediction_ks",
        "hybrid",
    ]

    contexts = [
        ("Recon", "IsolationForest"),
        ("Web", "XGBoost"),
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4),
        sharey=True,
    )

    for ax, (family, model) in zip(
        axes,
        contexts,
    ):

        subset = df[
            (df["held_out_family"] == family)
            & (df["model"] == model)
        ].set_index(
            "monitoring_method"
        ).reindex(methods)

        x = np.arange(len(methods))

        ax.bar(
            x,
            subset["warning_auroc_mean"],
            yerr=subset["warning_auroc_std"],
            capsize=4,
            color="#356AA0",
            alpha=0.85,
        )

        ax.axhline(
            0.5,
            linestyle="--",
            color="gray",
            linewidth=1,
        )

        ax.set_xticks(
            x,
            [METHOD_LABELS[m] for m in methods],
            rotation=45,
            ha="right",
        )

        ax.set_title(
            f"{family} - {MODEL_LABELS[model]}"
        )

        ax.set_ylim(0, 1.05)

        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("AUROC (mean ± SD)")

    fig.tight_layout()

    save_figure(
        fig,
        "13_multiseed_auroc_variability",
    )


# ============================================================
# FIGURE 14: PAIRED HYBRID COMPARISON
# ============================================================

def plot_paired_comparison() -> None:
    """Plot paired AUROC differences between hybrid and mean KS monitors."""

    df = primary_monitoring_subset(
        read_results(
            "paired_monitoring_comparison.csv"
        )
    )

    subset = df[
        (df["metric"] == "warning_auroc")
        & (df["method_a"] == "hybrid")
        & (df["method_b"] == "mean_ks")
    ].copy()

    subset["label"] = (
        subset["held_out_family"]
        + " - "
        + subset["model"].map(MODEL_LABELS)
    )

    y = np.arange(len(subset))

    mean = subset["mean_difference"].to_numpy()

    lower = subset["mc_ci_lower"].to_numpy()

    upper = subset["mc_ci_upper"].to_numpy()

    errors = np.vstack([
        mean - lower,
        upper - mean,
    ])

    fig, ax = plt.subplots(
        figsize=(7, 4.5),
    )

    ax.errorbar(
        mean,
        y,
        xerr=errors,
        fmt="o",
        color="#356AA0",
        capsize=4,
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_yticks(
        y,
        subset["label"],
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "AUROC difference: Hybrid - Mean KS"
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    ax.set_title(
        "Paired estimates with 95% MC intervals"
    )

    save_figure(
        fig,
        "14_paired_hybrid_comparison",
    )


# ============================================================
# FIGURE 15: DEGRADATION BY CONDITION
# ============================================================

def plot_degradation_conditions() -> None:
    """Compare degraded batch proportions by traffic condition across seeds."""

    df = primary_monitoring_subset(
        read_results(
            "multiseed_by_condition.csv"
        )
    )

    # Degradation labels do not depend on the monitor.
    # Select one method to avoid repeated observations.

    df = df[
        df["monitoring_method"] == "mean_ks"
    ]

    conditions = [
        "known",
        "mixed",
        "unseen",
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4),
        sharey=True,
    )

    x = np.arange(len(conditions))

    width = 0.24

    for ax, family in zip(axes, FAMILIES):

        for i, model in enumerate(MODELS):

            subset = df[
                (df["held_out_family"] == family)
                & (df["model"] == model)
            ]

            grouped = subset.groupby(
                "condition"
            )["degradation_prevalence"]

            means = grouped.mean().reindex(
                conditions
            )

            stds = grouped.std().reindex(
                conditions
            )

            ax.bar(
                x + (i - 1) * width,
                means,
                width,
                yerr=stds,
                capsize=3,
                color=COLORS[model],
                label=MODEL_LABELS[model],
            )

        ax.set_xticks(
            x,
            ["Known", "Mixed", "Unseen"],
        )

        ax.set_title(family)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel(
        "Degraded batch proportion"
    )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
    )

    fig.tight_layout(
        rect=[0, 0.10, 1, 1]
    )

    save_figure(
        fig,
        "15_degradation_by_traffic_condition",
    )


def main() -> None:
    """Generate figures 08 through 15 from saved reliability metrics."""

    print("\nGENERATING RELIABILITY FIGURES\n")

    plot_prevalence_performance()

    plot_unseen_recall()

    plot_monitoring_heatmaps()

    plot_reliability_quadrants()

    plot_multiseed_variability()

    plot_paired_comparison()

    plot_degradation_conditions()

    print(
        "\nALL RELIABILITY FIGURES "
        "GENERATED SUCCESSFULLY."
    )


if __name__ == "__main__":
    main()
