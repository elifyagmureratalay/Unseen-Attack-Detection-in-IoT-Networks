import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import RESULTS_DIR
from src.data_loader import load_experiment_data
from src.train_models import get_attack_scores

from src.evaluation import (
    evaluate_predictions,
    select_fpr_threshold,
)


MODEL_NAMES = [
    "RandomForest",
    "XGBoost",
    "IsolationForest",
]

EXPERIMENTS = [
    None,
    "Mirai",
    "Recon",
    "Web",
]

TARGET_FPR = 0.05


def main() -> None:
    """Reevaluate saved detectors at the validation FPR constraint."""

    results = []
    family_results = []

    for family in EXPERIMENTS:

        experiment = (
            "standard" if family is None
            else family
        )

        print("\n" + "=" * 60)
        print(f"EXPERIMENT: {experiment}")

        data = load_experiment_data(
            held_out_family=family
        )

        validation = data["validation"]
        test = data["test"]

        for name in MODEL_NAMES:

            if family is None:

                model_path = (
                    ROOT_DIR
                    / "models"
                    / "standard"
                    / f"{name}.joblib"
                )

            else:

                model_path = (
                    ROOT_DIR
                    / "models"
                    / "loafo"
                    / family
                    / f"{name}.joblib"
                )

            artifact = joblib.load(model_path)

            model = artifact["model"]
            features = artifact["features"]

            val_scores = get_attack_scores(
                name,
                model,
                validation[features],
            ).astype("float64")

            test_scores = get_attack_scores(
                name,
                model,
                test[features],
            ).astype("float64")

            low_fpr_threshold = (
                select_fpr_threshold(
                    validation["label"],
                    val_scores,
                    target_fpr=TARGET_FPR,
                )
            )

            thresholds = {
                "max_f1": artifact["threshold"],
                "fpr_5_percent": low_fpr_threshold,
            }

            for method, threshold in thresholds.items():

                val_predictions = (
                    val_scores >= threshold
                ).astype(int)

                test_predictions = (
                    test_scores >= threshold
                ).astype(int)

                val_metrics = evaluate_predictions(
                    validation["label"],
                    val_predictions,
                    val_scores,
                )

                test_metrics = evaluate_predictions(
                    test["label"],
                    test_predictions,
                    test_scores,
                )

                results.append({
                    "experiment": experiment,
                    "model": name,
                    "threshold_method": method,
                    "threshold": threshold,
                    "validation_fpr": val_metrics["fpr"],
                    "validation_recall": val_metrics["recall"],
                    **test_metrics,
                })

                pred_df = test[
                    ["attack_family", "label"]
                ].copy()

                pred_df["prediction"] = test_predictions

                for attack_family, group in pred_df[
                    pred_df["label"] == 1
                ].groupby("attack_family"):

                    recall = group["prediction"].mean()

                    family_results.append({
                        "experiment": experiment,
                        "model": name,
                        "threshold_method": method,
                        "attack_family": attack_family,
                        "samples": len(group),
                        "recall": float(recall),
                        "fnr": float(1 - recall),
                    })

                print(f"\n{name} | {method}")
                print(f"Threshold: {threshold:.6f}")
                print(f"Validation FPR: {val_metrics['fpr']:.4f}")
                print(f"Test FPR: {test_metrics['fpr']:.4f}")
                print(f"Test Recall: {test_metrics['recall']:.4f}")
                print(f"Test F1: {test_metrics['f1']:.4f}")

    output_dir = RESULTS_DIR / "metrics"

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "low_fpr_results.csv",
        index=False,
    )

    pd.DataFrame(family_results).to_csv(
        output_dir / "low_fpr_by_family.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("FINAL LOW-FPR COMPARISON")

    print(
        results_df[
            [
                "experiment",
                "model",
                "threshold_method",
                "validation_fpr",
                "recall",
                "f1",
                "fpr",
                "fnr",
            ]
        ].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()