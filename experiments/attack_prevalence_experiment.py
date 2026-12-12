"""
Controlled unseen attack prevalence experiment.

Evaluates existing LOAFO models under different attack
prevalence levels and validation-calibrated IDS thresholds.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT_DIR))

from src.reliability_config import (
    HELD_OUT_FAMILIES,
    MODEL_NAMES,
    ATTACK_PREVALENCE_LEVELS,
    PRIMARY_SEED,
    TARGET_IDS_FPR,
    BATCHES_PER_SCENARIO,
    RELIABILITY_METRICS_DIR,
)

from src.reliability_data import load_reliability_data

from src.batch_generator import TrafficBatch, make_traffic_batches

from src.reliability_evaluation import (
    compute_detection_metrics,
    safe_divide,
)

from src.train_models import ModelArtifact, get_attack_scores

from src.evaluation import (
    select_threshold,
    select_fpr_threshold,
)


METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr",
    "specificity",
    "balanced_accuracy",
    "roc_auc",
    "average_precision",
]


# ============================================================
# IDS THRESHOLD CALIBRATION
# ============================================================

def calibrate_thresholds(
    name: str,
    artifact: ModelArtifact,
    validation: pd.DataFrame,
) -> tuple[dict[str, float], np.ndarray]:
    """Return the two validation cutoffs and the attack scores used to fit them."""

    features = artifact["features"]

    scores = get_attack_scores(
        name,
        artifact["model"],
        validation[features],
    ).astype("float64")

    y_true = validation["label"].to_numpy()

    max_f1_threshold, _ = select_threshold(
        y_true,
        scores,
    )

    low_fpr_threshold = select_fpr_threshold(
        y_true,
        scores,
        target_fpr=TARGET_IDS_FPR,
    )

    return {
        "max_f1": float(max_f1_threshold),
        "fpr_5_percent": float(low_fpr_threshold),
    }, scores


# ============================================================
# BATCH EVALUATION
# ============================================================

def evaluate_batch(
    item: TrafficBatch,
    name: str,
    artifact: ModelArtifact,
    thresholds: dict[str, float],
) -> list[dict[str, object]]:
    """Compute detection metrics for each threshold on the same batch."""

    batch = item["data"]

    scores = get_attack_scores(
        name,
        artifact["model"],
        batch[artifact["features"]],
    ).astype("float64")

    rows = []

    for threshold_method, threshold in thresholds.items():

        predictions = (
            scores >= threshold
        ).astype(int)

        metrics = compute_detection_metrics(
            y_true=batch["label"],
            y_pred=predictions,
            scores=scores,
        )

        metadata = {
            key: value
            for key, value in item.items()
            if key != "data"
        }

        rows.append({
            **metadata,
            "model": name,
            "threshold_method": threshold_method,
            "threshold": threshold,
            **metrics,
        })

    return rows


# ============================================================
# AGGREGATED RESULTS
# ============================================================

def summarize_results(batch_results: pd.DataFrame) -> pd.DataFrame:
    """Report batch means and pooled detection rates for each scenario."""

    group_columns = [
        "held_out_family",
        "model",
        "threshold_method",
        "prevalence",
        "seed",
    ]

    rows = []

    for keys, group in batch_results.groupby(
        group_columns
    ):

        row = dict(zip(group_columns, keys))

        row["batches"] = len(group)

        for metric in METRIC_COLUMNS:

            row[f"{metric}_mean"] = (
                group[metric].mean()
            )

            row[f"{metric}_std"] = (
                group[metric].std()
            )

        # Aggregate confusion matrix.
        # Important for low-prevalence scenarios.

        tp = int(group["tp"].sum())
        tn = int(group["tn"].sum())
        fp = int(group["fp"].sum())
        fn = int(group["fn"].sum())

        pooled_recall = safe_divide(
            tp, tp + fn
        )

        pooled_fpr = safe_divide(
            fp, fp + tn
        )

        row.update({
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "pooled_recall": pooled_recall,
            "pooled_precision": safe_divide(
                tp, tp + fp
            ),
            "pooled_fpr": pooled_fpr,
            "pooled_fnr": safe_divide(
                fn, fn + tp
            ),
            "pooled_f1": (
                safe_divide(
                    2 * tp,
                    2 * tp + fp + fn,
                )
                if tp + fn > 0
                else np.nan
            ),
            "pooled_balanced_accuracy": (
                (pooled_recall + 1 - pooled_fpr) / 2
            ),
        })

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main() -> None:
    """Evaluate both IDS policies across the six prevalence levels."""

    all_results = []
    calibration_results = []

    RELIABILITY_METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for family in HELD_OUT_FAMILIES:

        print("\n" + "=" * 60)
        print("HELD-OUT FAMILY:", family)
        print("=" * 60)

        data = load_reliability_data(
            held_out_family=family
        )

        validation = data["validation_roles"][
            "ids_threshold"
        ]

        # Use identical batches across all models
        # and threshold strategies.

        all_batches = []

        for prevalence in ATTACK_PREVALENCE_LEVELS:

            batches = make_traffic_batches(
                df=data["test"],
                held_out_family=family,
                prevalence=prevalence,
                condition="unseen",
                seed=PRIMARY_SEED,
            )

            all_batches.extend(batches)

        print("Generated batches:", len(all_batches))

        for name in MODEL_NAMES:

            print("\nModel:", name)

            artifact = joblib.load(
                ROOT_DIR
                / "models"
                / "loafo"
                / family
                / f"{name}.joblib"
            )

            assert artifact["held_out_family"] == family

            assert artifact["features"] == data["features"]

            thresholds, val_scores = calibrate_thresholds(
                name,
                artifact,
                validation,
            )

            for method, threshold in thresholds.items():

                val_predictions = (
                    val_scores >= threshold
                ).astype(int)

                val_metrics = compute_detection_metrics(
                    validation["label"],
                    val_predictions,
                    val_scores,
                )

                calibration_results.append({
                    "held_out_family": family,
                    "model": name,
                    "threshold_method": method,
                    "threshold": threshold,
                    **val_metrics,
                })

                print(
                    f"  {method}: "
                    f"threshold={threshold:.6f}, "
                    f"validation FPR="
                    f"{val_metrics['fpr']:.4f}"
                )

                if method == "fpr_5_percent":

                    assert (
                        val_metrics["fpr"]
                        <= TARGET_IDS_FPR + 1e-9
                    )

            for item in all_batches:

                rows = evaluate_batch(
                    item,
                    name,
                    artifact,
                    thresholds,
                )

                all_results.extend(rows)

    batch_results = pd.DataFrame(
        all_results
    )

    calibration_df = pd.DataFrame(
        calibration_results
    )

    summary = summarize_results(
        batch_results
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    expected_rows = (
        len(HELD_OUT_FAMILIES)
        * len(MODEL_NAMES)
        * len(ATTACK_PREVALENCE_LEVELS)
        * BATCHES_PER_SCENARIO
        * 2
    )

    assert len(batch_results) == expected_rows

    benign_only = batch_results[
        batch_results["prevalence"] == 0
    ]

    assert benign_only["recall"].isna().all()
    assert benign_only["fnr"].isna().all()
    assert benign_only["f1"].isna().all()

    assert benign_only[
        "balanced_accuracy"
    ].isna().all()

    valid_batches = batch_results[
        batch_results["prevalence"] > 0
    ]

    assert np.allclose(
        valid_batches["recall"]
        + valid_batches["fnr"],
        1.0,
    )

    assert not batch_results.duplicated(
        subset=[
            "batch_id",
            "model",
            "threshold_method",
        ]
    ).any()

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    batch_results.to_csv(
        RELIABILITY_METRICS_DIR
        / "prevalence_batch_results.csv",
        index=False,
    )

    summary.to_csv(
        RELIABILITY_METRICS_DIR
        / "prevalence_summary.csv",
        index=False,
    )

    calibration_df.to_csv(
        RELIABILITY_METRICS_DIR
        / "prevalence_threshold_calibration.csv",
        index=False,
    )

    columns = [
        "held_out_family",
        "model",
        "threshold_method",
        "prevalence",
        "pooled_recall",
        "pooled_fpr",
        "pooled_f1",
        "pooled_balanced_accuracy",
    ]

    print("\n" + "=" * 60)
    print("FINAL PREVALENCE RESULTS")
    print("=" * 60)

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBatch result rows:", len(batch_results))
    print("Summary rows:", len(summary))
    print("Calibration rows:", len(calibration_df))

    print("\nAll prevalence experiment checks passed.")
    print("Results saved to:", RELIABILITY_METRICS_DIR)


if __name__ == "__main__":
    main()