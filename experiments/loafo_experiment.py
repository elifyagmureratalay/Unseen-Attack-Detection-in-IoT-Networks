import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import RESULTS_DIR

from src.data_loader import load_experiment_data

from src.train_models import (
    create_models,
    fit_model,
    get_attack_scores,
)

from src.evaluation import (
    evaluate_predictions,
    select_threshold,
)


HELD_OUT_FAMILIES = [
    "Mirai",
    "Recon",
    "Web",
]


def main() -> None:
    """Fit with one family excluded and compare predictions on matched rows."""

    results = []
    paired_results = []

    output_dir = RESULTS_DIR / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    for family in HELD_OUT_FAMILIES:

        print("\n" + "=" * 70)
        print(f"HELD-OUT ATTACK FAMILY: {family}")
        print("=" * 70)

        data = load_experiment_data(
            held_out_family=family
        )

        train = data["train"]
        validation = data["validation"]
        test = data["test"]
        features = data["features"]

        assert family not in train["attack_family"].unique()
        assert family not in validation["attack_family"].unique()

        print(f"Training rows: {len(train):,}")
        print(f"Validation rows: {len(validation):,}")
        print(f"Test rows: {len(test):,}")

        print("\nTraining families:")
        print(train["attack_family"].value_counts())

        print("\nTest families:")
        print(test["attack_family"].value_counts())

        print("\nOverlap audit:")
        print(data["overlap_audit"])

        X_train = train[features]
        y_train = train["label"]

        X_val = validation[features]
        y_val = validation["label"]

        X_test = test[features]
        y_test = test["label"]

        models = create_models()

        models_dir = (
            ROOT_DIR / "models" / "loafo" / family
        )

        models_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for name, model in models.items():

            print("\n" + "-" * 60)
            print(f"Training: {name}")

            start = time.perf_counter()

            model = fit_model(
                name,
                model,
                X_train,
                y_train,
            )

            training_time = (
                time.perf_counter() - start
            )

            val_scores = get_attack_scores(
                name,
                model,
                X_val,
            )

            threshold, validation_f1 = (
                select_threshold(
                    y_val,
                    val_scores,
                )
            )

            start = time.perf_counter()

            test_scores = get_attack_scores(
                name,
                model,
                X_test,
            )

            predictions = (
                test_scores >= threshold
            ).astype(int)

            inference_time = (
                time.perf_counter() - start
            )

            metrics = evaluate_predictions(
                y_test,
                predictions,
                test_scores,
            )

            metrics.update({
                "model": name,
                "held_out_family": family,
                "threshold": threshold,
                "validation_f1": validation_f1,
                "train_rows": len(train),
                "validation_rows": len(validation),
                "test_rows": len(test),
                "training_time_seconds": training_time,
                "inference_time_seconds": inference_time,
                **data["overlap_audit"],
            })

            results.append(metrics)

            print(f"Threshold: {threshold:.6f}")
            print(f"Validation F1: {validation_f1:.4f}")
            print(f"Test recall: {metrics['recall']:.4f}")
            print(f"Test F1: {metrics['f1']:.4f}")
            print(f"Test FPR: {metrics['fpr']:.4f}")
            print(f"Test FNR: {metrics['fnr']:.4f}")

            predictions_df = test[
                [
                    "attack_family",
                    "attack_type",
                    "label",
                    "source_file",
                    "source_row",
                ]
            ].copy()

            predictions_df["score"] = test_scores
            predictions_df["prediction"] = predictions

            predictions_df.to_parquet(
                output_dir
                / f"loafo_{family}_{name}_predictions.parquet",
                index=False,
            )

            joblib.dump(
                {
                    "model": model,
                    "threshold": threshold,
                    "features": features,
                    "held_out_family": family,
                },
                models_dir / f"{name}.joblib",
            )

            # Compare known and unseen predictions
            # on exactly the same test records.

            standard_predictions = pd.read_parquet(
                output_dir
                / f"standard_{name}_predictions.parquet"
            )

            standard_predictions = standard_predictions[
                [
                    "source_file",
                    "source_row",
                    "prediction",
                    "score",
                ]
            ]

            paired = predictions_df.merge(
                standard_predictions,
                on=["source_file", "source_row"],
                suffixes=("_unseen", "_known"),
                validate="one_to_one",
            )

            known_metrics = evaluate_predictions(
                paired["label"],
                paired["prediction_known"],
                paired["score_known"],
            )

            unseen_metrics = evaluate_predictions(
                paired["label"],
                paired["prediction_unseen"],
                paired["score_unseen"],
            )

            paired_results.append({
                "model": name,
                "attack_family": family,
                "paired_samples": len(paired),
                "known_recall": known_metrics["recall"],
                "unseen_recall": unseen_metrics["recall"],
                "recall_drop": (
                    known_metrics["recall"]
                    - unseen_metrics["recall"]
                ),
                "known_f1": known_metrics["f1"],
                "unseen_f1": unseen_metrics["f1"],
                "f1_drop": (
                    known_metrics["f1"]
                    - unseen_metrics["f1"]
                ),
                "known_fpr": known_metrics["fpr"],
                "unseen_fpr": unseen_metrics["fpr"],
            })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "loafo_results.csv",
        index=False,
    )

    paired_df = pd.DataFrame(paired_results)

    paired_df.to_csv(
        output_dir / "known_vs_unseen_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("FINAL LOAFO RESULTS")

    print(
        results_df[
            [
                "held_out_family",
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "fpr",
                "fnr",
                "roc_auc",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nKNOWN VS UNSEEN COMPARISON")

    print(
        paired_df[
            [
                "attack_family",
                "model",
                "known_recall",
                "unseen_recall",
                "recall_drop",
                "known_f1",
                "unseen_f1",
                "f1_drop",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nLOAFO experiments completed.")


if __name__ == "__main__":
    main()