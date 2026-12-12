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


def main() -> None:
    """Train and evaluate all three detectors with every family represented."""

    print("STANDARD DETECTION EXPERIMENT")

    data = load_experiment_data()

    train = data["train"]
    validation = data["validation"]
    test = data["test"]
    features = data["features"]

    X_train = train[features]
    y_train = train["label"]

    X_val = validation[features]
    y_val = validation["label"]

    X_test = test[features]
    y_test = test["label"]

    print(f"\nTraining rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Features: {len(features)}")

    models = create_models()

    results = []
    family_results = []

    models_dir = ROOT_DIR / "models" / "standard"
    models_dir.mkdir(parents=True, exist_ok=True)

    output_dir = RESULTS_DIR / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(f"Training: {name}")

        start_time = time.perf_counter()

        model = fit_model(
            name,
            model,
            X_train,
            y_train,
        )

        training_time = (
            time.perf_counter() - start_time
        )

        # Threshold selection on validation data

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

        # Final evaluation on test data

        start_time = time.perf_counter()

        test_scores = get_attack_scores(
            name,
            model,
            X_test,
        )

        test_predictions = (
            test_scores >= threshold
        ).astype(int)

        inference_time = (
            time.perf_counter() - start_time
        )

        metrics = evaluate_predictions(
            y_test,
            test_predictions,
            test_scores,
        )

        metrics.update({
            "model": name,
            "threshold": threshold,
            "validation_f1": validation_f1,
            "training_time_seconds": training_time,
            "inference_time_seconds": inference_time,
        })

        results.append(metrics)

        print(f"Threshold: {threshold:.6f}")
        print(f"Validation F1: {validation_f1:.4f}")

        for metric, value in metrics.items():

            if isinstance(value, float):
                print(f"{metric}: {value:.4f}")

        # Per-family recall and false negative rate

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
        predictions_df["prediction"] = test_predictions

        attacks = predictions_df[
            predictions_df["label"] == 1
        ]

        for family, group in attacks.groupby(
            "attack_family"
        ):

            recall = group["prediction"].mean()

            family_results.append({
                "model": name,
                "attack_family": family,
                "samples": len(group),
                "recall": float(recall),
                "fnr": float(1 - recall),
            })

        predictions_df.to_parquet(
            output_dir / f"standard_{name}_predictions.parquet",
            index=False,
        )

        # Save model and threshold

        joblib.dump(
            {
                "model": model,
                "threshold": threshold,
                "features": features,
            },
            models_dir / f"{name}.joblib",
        )

        print(f"\n{name} completed.")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "standard_detection_results.csv",
        index=False,
    )

    family_df = pd.DataFrame(family_results)

    family_df.to_csv(
        output_dir / "standard_detection_by_family.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")

    print(
        results_df[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "fpr",
                "fnr",
                "roc_auc",
                "training_time_seconds",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nPER-FAMILY RECALL")

    print(
        family_df.pivot(
            index="attack_family",
            columns="model",
            values="recall",
        ).round(4).to_string()
    )

    print("\nStandard detection experiment completed.")


if __name__ == "__main__":
    main()