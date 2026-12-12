"""Kolmogorov-Smirnov distribution shift experiment."""

import sys
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import RESULTS_DIR, RANDOM_SEED
from src.data_loader import load_experiment_data
from src.train_models import ModelArtifact, get_attack_scores
from src.evaluation import evaluate_predictions

from src.shift_monitor import (
    compute_ks_scores,
    aggregate_ks_score,
    select_warning_threshold,
)


HELD_OUT_FAMILIES = ["Mirai", "Recon", "Web"]

MODEL_NAMES = [
    "RandomForest",
    "XGBoost",
    "IsolationForest",
]

BENIGN_PER_BATCH = 350
ATTACK_PER_BATCH = 150

DEGRADATION_MARGIN = 0.05


class PhaseOneBatch(TypedDict):
    """Traffic for one attack family at a fixed prevalence."""

    batch_id: str
    batch_family: str
    data: pd.DataFrame


class ThresholdArtifact(ModelArtifact):
    """A fitted detector with its Phase 1 validation cutoff."""

    threshold: float


def make_reference(train: pd.DataFrame) -> pd.DataFrame:
    """Sample 7,000 benign rows and 3,000 known attacks from training."""

    benign = train[train["label"] == 0]
    attack = train[train["label"] == 1]

    return pd.concat([
        benign.sample(
            n=7000,
            random_state=RANDOM_SEED,
        ),
        attack.sample(
            n=3000,
            random_state=RANDOM_SEED,
        ),
    ], ignore_index=True)


def make_batches(
    df: pd.DataFrame,
    families: list[str],
    batches_per_family: int | dict[str, int],
) -> list[PhaseOneBatch]:
    """Form disjoint batches, stopping when either traffic pool runs out."""

    rng = np.random.default_rng(RANDOM_SEED)

    benign = df[df["label"] == 0]

    benign = benign.iloc[
        rng.permutation(len(benign))
    ].reset_index(drop=True)

    benign_offset = 0

    batches = []

    for family in families:

        attacks = df[
            df["attack_family"] == family
        ]

        attacks = attacks.iloc[
            rng.permutation(len(attacks))
        ].reset_index(drop=True)

        if isinstance(batches_per_family, dict):
            n_batches = batches_per_family[family]
        else:
            n_batches = batches_per_family

        for i in range(n_batches):

            attack_start = i * ATTACK_PER_BATCH
            attack_end = attack_start + ATTACK_PER_BATCH

            benign_end = (
                benign_offset + BENIGN_PER_BATCH
            )

            if attack_end > len(attacks):
                break

            if benign_end > len(benign):
                break

            batch = pd.concat([
                benign.iloc[benign_offset:benign_end],
                attacks.iloc[attack_start:attack_end],
            ], ignore_index=True)

            benign_offset = benign_end

            batches.append({
                "batch_id": f"{family}_{i}",
                "batch_family": family,
                "data": batch,
            })

    return batches


def evaluate_batches(
    batches: list[PhaseOneBatch],
    reference: pd.DataFrame,
    name: str,
    artifact: ThresholdArtifact,
) -> pd.DataFrame:
    """Pair feature shifts with detection metrics for one fitted model."""

    rows = []

    for item in batches:

        batch = item["data"]

        feature_scores = compute_ks_scores(
            reference,
            batch,
        )

        ks_score = aggregate_ks_score(
            feature_scores
        )

        scores = get_attack_scores(
            name,
            artifact["model"],
            batch[artifact["features"]],
        )

        predictions = (
            scores >= artifact["threshold"]
        ).astype(int)

        metrics = evaluate_predictions(
            batch["label"],
            predictions,
        )

        balanced_accuracy = (
            metrics["recall"]
            + 1 - metrics["fpr"]
        ) / 2

        rows.append({
            "batch_id": item["batch_id"],
            "batch_family": item["batch_family"],
            "model": name,
            "ks_score": ks_score,
            "balanced_accuracy": balanced_accuracy,
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "fpr": metrics["fpr"],
            **{
                f"ks_{k}": v
                for k, v in feature_scores.items()
            },
        })

    return pd.DataFrame(rows)


def safe_divide(numerator: float, denominator: float) -> float:
    """Return NaN when the conditional rate has no denominator."""

    return (
        numerator / denominator
        if denominator else np.nan
    )


def warning_metrics(
    degraded: ArrayLike,
    warnings: ArrayLike,
) -> dict[str, float | int]:
    """Treat degraded batches as positives when assessing warnings."""

    tn, fp, fn, tp = confusion_matrix(
        degraded,
        warnings,
        labels=[0, 1],
    ).ravel()

    return {
        "warning_precision": safe_divide(tp, tp + fp),
        "warning_recall": safe_divide(tp, tp + fn),
        "false_warning_rate": safe_divide(fp, fp + tn),
        "warning_tp": int(tp),
        "warning_fp": int(fp),
        "warning_fn": int(fn),
        "warning_tn": int(tn),
    }


def main() -> None:
    """Calibrate warnings on validation batches and score each held-out family."""

    all_batches = []
    summary = []

    for family in HELD_OUT_FAMILIES:

        print("\n" + "=" * 60)
        print(f"KS MONITORING: {family}")

        data = load_experiment_data(
            held_out_family=family
        )

        reference = make_reference(
            data["train"]
        )

        known_families = sorted(
            set(data["validation"]["attack_family"])
            - {"Benign"}
        )

        validation_batches = make_batches(
            data["validation"],
            known_families,
            batches_per_family=8,
        )

        test_batches = make_batches(
            data["test"],
            [family],
            batches_per_family=30,
        )

        print(
            f"Validation batches: "
            f"{len(validation_batches)}"
        )

        print(
            f"Test batches: "
            f"{len(test_batches)}"
        )

        for name in MODEL_NAMES:

            artifact = joblib.load(
                ROOT_DIR
                / "models"
                / "loafo"
                / family
                / f"{name}.joblib"
            )

            val_df = evaluate_batches(
                validation_batches,
                reference,
                name,
                artifact,
            )

            baseline_performance = float(
                val_df["balanced_accuracy"].median()
            )

            degradation_threshold = (
                baseline_performance
                - DEGRADATION_MARGIN
            )

            val_df["degraded"] = (
                val_df["balanced_accuracy"]
                < degradation_threshold
            ).astype(int)

            warning_threshold, method = (
                select_warning_threshold(
                    val_df["ks_score"],
                    val_df["degraded"],
                )
            )

            val_df["warning"] = (
                val_df["ks_score"]
                >= warning_threshold
            ).astype(int)

            test_df = evaluate_batches(
                test_batches,
                reference,
                name,
                artifact,
            )

            test_df["degraded"] = (
                test_df["balanced_accuracy"]
                < degradation_threshold
            ).astype(int)

            test_df["warning"] = (
                test_df["ks_score"]
                >= warning_threshold
            ).astype(int)

            # Phase 1 correlates KS with balanced accuracy. A negative
            # correlation links larger shifts to poorer detection.
            correlation, pvalue = spearmanr(
                test_df["ks_score"],
                test_df["balanced_accuracy"],
            )

            metrics = warning_metrics(
                test_df["degraded"],
                test_df["warning"],
            )

            summary.append({
                "held_out_family": family,
                "model": name,
                "validation_baseline": baseline_performance,
                "degradation_threshold": degradation_threshold,
                "warning_threshold": warning_threshold,
                "threshold_method": method,
                "validation_degraded_batches": int(
                    val_df["degraded"].sum()
                ),
                "test_batches": len(test_df),
                "degraded_batches": int(
                    test_df["degraded"].sum()
                ),
                "warnings": int(
                    test_df["warning"].sum()
                ),
                "mean_ks": test_df["ks_score"].mean(),
                "mean_balanced_accuracy": (
                    test_df["balanced_accuracy"].mean()
                ),
                "spearman_correlation": correlation,
                "spearman_pvalue": pvalue,
                **metrics,
            })

            val_df["split"] = "validation"
            test_df["split"] = "test"

            val_df["held_out_family"] = family
            test_df["held_out_family"] = family

            all_batches.extend([val_df, test_df])

            print(f"\n{name}")
            print(f"KS threshold: {warning_threshold:.4f}")
            print(f"Degradation threshold: {degradation_threshold:.4f}")
            print(f"Spearman correlation: {correlation:.4f}")
            print(f"Warning metrics: {metrics}")

    output_dir = RESULTS_DIR / "metrics"

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        output_dir / "ks_monitoring_results.csv",
        index=False,
    )

    pd.concat(
        all_batches,
        ignore_index=True,
    ).to_csv(
        output_dir / "ks_batch_results.csv",
        index=False,
    )

    print("\nFINAL KS MONITORING RESULTS")

    print(
        summary_df[
            [
                "held_out_family",
                "model",
                "mean_ks",
                "mean_balanced_accuracy",
                "degraded_batches",
                "warnings",
                "warning_precision",
                "warning_recall",
                "false_warning_rate",
                "spearman_correlation",
            ]
        ].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()

