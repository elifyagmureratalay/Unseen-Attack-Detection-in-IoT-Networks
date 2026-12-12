import sys
from pathlib import Path

import joblib
import pandas as pd

from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR

from src.data_loader import (
    load_experiment_data,
    remove_overlap,
)

from experiments.ks_monitoring import (
    make_reference,
    make_batches,
    evaluate_batches,
    warning_metrics,
    HELD_OUT_FAMILIES,
    MODEL_NAMES,
)


def main() -> None:
    """Apply the frozen Phase 1 cutoffs to known and unseen test batches."""

    output_dir = RESULTS_DIR / "metrics"

    calibration = pd.read_csv(
        output_dir / "ks_monitoring_results.csv"
    )

    results = []
    all_batches = []

    for family in HELD_OUT_FAMILIES:

        print("\n" + "=" * 60)
        print(f"EXTENDED KS MONITORING: {family}")

        data = load_experiment_data(
            held_out_family=family
        )

        train = data["train"]
        validation = data["validation"]
        features = data["features"]

        # Load all known and unseen test families.

        test = pd.read_parquet(
            PROCESSED_DATA_DIR / "test.parquet"
        )

        test, _ = remove_overlap(
            train, test, features
        )

        test, _ = remove_overlap(
            validation, test, features
        )

        reference = make_reference(train)

        families = sorted(
            set(test["attack_family"])
            - {"Benign"}
        )

        batch_counts = {
            attack_family: (
                30 if attack_family == family else 4
            )
            for attack_family in families
        }

        batches = make_batches(
            test,
            families,
            batches_per_family=batch_counts,
        )

        print(f"Total batches: {len(batches)}")

        known_count = sum(
            b["batch_family"] != family
            for b in batches
        )

        unseen_count = sum(
            b["batch_family"] == family
            for b in batches
        )

        print(f"Known batches: {known_count}")
        print(f"Unseen batches: {unseen_count}")

        assert known_count == 24
        assert unseen_count == 30

        for name in MODEL_NAMES:

            artifact = joblib.load(
                ROOT_DIR
                / "models"
                / "loafo"
                / family
                / f"{name}.joblib"
            )

            thresholds = calibration[
                (calibration["held_out_family"] == family)
                & (calibration["model"] == name)
            ].iloc[0]

            warning_threshold = float(
                thresholds["warning_threshold"]
            )

            degradation_threshold = float(
                thresholds["degradation_threshold"]
            )

            batch_df = evaluate_batches(
                batches,
                reference,
                name,
                artifact,
            )

            batch_df["held_out_family"] = family

            batch_df["condition"] = (
                batch_df["batch_family"]
                .eq(family)
                .map({
                    True: "unseen",
                    False: "known",
                })
            )

            batch_df["degraded"] = (
                batch_df["balanced_accuracy"]
                < degradation_threshold
            ).astype(int)

            batch_df["warning"] = (
                batch_df["ks_score"]
                >= warning_threshold
            ).astype(int)

            metrics = warning_metrics(
                batch_df["degraded"],
                batch_df["warning"],
            )

            # As in the primary Phase 1 study, a negative KS correlation
            # with balanced accuracy links larger shifts to degradation.
            correlation, pvalue = spearmanr(
                batch_df["ks_score"],
                batch_df["balanced_accuracy"],
            )

            # Baseline: always generate a warning.

            always_warn = warning_metrics(
                batch_df["degraded"],
                [1] * len(batch_df),
            )

            results.append({
                "held_out_family": family,
                "model": name,
                "test_batches": len(batch_df),
                "degraded_batches": int(
                    batch_df["degraded"].sum()
                ),
                "non_degraded_batches": int(
                    (batch_df["degraded"] == 0).sum()
                ),
                "warnings": int(
                    batch_df["warning"].sum()
                ),
                "warning_threshold": warning_threshold,
                "degradation_threshold": degradation_threshold,
                "spearman_correlation": correlation,
                "spearman_pvalue": pvalue,
                "always_warn_precision": (
                    always_warn["warning_precision"]
                ),
                "always_warn_recall": (
                    always_warn["warning_recall"]
                ),
                "always_warn_fwr": (
                    always_warn["false_warning_rate"]
                ),
                **metrics,
            })

            all_batches.append(batch_df)

            print(f"\n{name}")
            print(f"Warning metrics: {metrics}")
            print(f"Spearman correlation: {correlation:.4f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "ks_extended_results.csv",
        index=False,
    )

    pd.concat(
        all_batches,
        ignore_index=True,
    ).to_csv(
        output_dir / "ks_extended_batches.csv",
        index=False,
    )

    print("\nFINAL EXTENDED KS RESULTS")

    print(
        results_df[
            [
                "held_out_family",
                "model",
                "degraded_batches",
                "non_degraded_batches",
                "warning_precision",
                "warning_recall",
                "false_warning_rate",
                "always_warn_precision",
                "spearman_correlation",
            ]
        ].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()
