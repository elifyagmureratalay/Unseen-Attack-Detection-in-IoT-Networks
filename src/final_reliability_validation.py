from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RELIABILITY = ROOT / "results" / "reliability"

METRICS = RELIABILITY / "metrics"
CALIBRATION = RELIABILITY / "calibration"
FIGURES = RELIABILITY / "figures"

FAMILIES = {"Mirai", "Recon", "Web"}

MODELS = {
    "RandomForest",
    "XGBoost",
    "IsolationForest",
}

SEEDS = {42, 123, 2026, 7, 99}

PREVALENCES = {
    0.00, 0.01, 0.05,
    0.10, 0.25, 0.50,
}


def check_csv(directory, filename, expected_rows=None):

    path = directory / filename

    assert path.is_file(), f"Missing file: {path}"

    df = pd.read_csv(path, low_memory=False)

    assert not df.empty, f"Empty file: {filename}"

    if expected_rows is not None:

        assert len(df) == expected_rows, (
            f"{filename}: expected {expected_rows}, "
            f"found {len(df)}"
        )

    print(f"[OK] {filename}: {len(df):,} rows")

    return df


def validate_detection(df):

    required = {
        "tp", "tn", "fp", "fn",
        "recall", "fnr", "fpr",
        "balanced_accuracy",
    }

    assert required.issubset(df.columns)

    tp = df["tp"]
    tn = df["tn"]
    fp = df["fp"]
    fn = df["fn"]

    attack_count = tp + fn
    benign_count = tn + fp

    assert ((tp + tn + fp + fn) == 500).all()

    recall = tp / attack_count.replace(0, np.nan)
    fnr = fn / attack_count.replace(0, np.nan)
    fpr = fp / benign_count.replace(0, np.nan)

    balanced_accuracy = (
        recall + (1 - fpr)
    ) / 2

    for metric, expected in {
        "recall": recall,
        "fnr": fnr,
        "fpr": fpr,
        "balanced_accuracy": balanced_accuracy,
    }.items():

        assert np.allclose(
            df[metric],
            expected,
            equal_nan=True,
        ), f"Inconsistent metric: {metric}"

    benign_only = attack_count == 0

    assert df.loc[
        benign_only, "recall"
    ].isna().all()

    assert df.loc[
        benign_only, "fnr"
    ].isna().all()

    assert df.loc[
        benign_only, "balanced_accuracy"
    ].isna().all()

    print("[OK] Confusion matrix consistency")
    print("[OK] Detection metric consistency")
    print("[OK] Benign-only batch handling")


def validate_importance(df):

    assert (df["weight"] >= 0).all()

    counts = df.groupby([
        "held_out_family",
        "model",
    ])["weight"].count()

    sums = df.groupby([
        "held_out_family",
        "model",
    ])["weight"].sum()

    assert len(counts) == 9
    assert (counts == 39).all()
    assert np.allclose(sums, 1.0)

    print("[OK] All feature weights are normalized")


def validate_calibration(df):

    assert df["unseen_attack_count"].eq(0).all()

    print("[OK] No unseen attacks in calibration")


def validate_range(df, columns):

    for column in columns:

        if column not in df.columns:
            continue

        values = df[column].dropna()

        assert np.isfinite(values).all()

        assert values.between(
            -1e-8, 1 + 1e-8
        ).all(), f"Invalid range: {column}"


def validate_coverage(df):

    if "held_out_family" in df.columns:

        assert set(df["held_out_family"]) == FAMILIES

    if "model" in df.columns:

        assert set(df["model"]) == MODELS

    if "seed" in df.columns:

        assert set(df["seed"]) == SEEDS

    print("[OK] Experimental coverage")


def validate_figures():

    names = [
        "08_prevalence_detection_performance",
        "09_low_fpr_unseen_recall",
        "10_multiseed_monitoring_auroc",
        "11_multiseed_false_warning_rate",
        "12_reliability_quadrants",
        "13_multiseed_auroc_variability",
        "14_paired_hybrid_comparison",
        "15_degradation_by_traffic_condition",
    ]

    for name in names:

        for extension in ["png", "pdf"]:

            path = FIGURES / f"{name}.{extension}"

            assert path.is_file(), f"Missing: {path}"
            assert path.stat().st_size > 0

            with path.open("rb") as file:

                header = file.read(8)

            if extension == "png":

                assert header == b"\x89PNG\r\n\x1a\n"

            else:

                assert header.startswith(b"%PDF-")

            print(f"[OK] {path.name}")


def main():

    print("=" * 70)
    print("FINAL RELIABILITY PROJECT VALIDATION")
    print("=" * 70)

    print("\n1. PREVALENCE ANALYSIS")

    prevalence = check_csv(
        METRICS,
        "prevalence_batch_results.csv",
        1728,
    )

    check_csv(
        METRICS,
        "prevalence_summary.csv",
        108,
    )

    check_csv(
        METRICS,
        "prevalence_threshold_calibration.csv",
        18,
    )

    validate_detection(prevalence)

    assert set(prevalence["prevalence"]) == PREVALENCES

    print("\n2. FEATURE IMPORTANCE")

    importance = check_csv(
        CALIBRATION,
        "feature_importance_weights.csv",
        351,
    )

    validate_importance(importance)

    print("\n3. MONITOR CALIBRATION")

    feature_calibration = check_csv(
        CALIBRATION,
        "feature_monitoring_calibration_batches.csv",
        1494,
    )

    validate_calibration(feature_calibration)

    check_csv(
        CALIBRATION,
        "feature_monitoring_thresholds.csv",
        288,
    )

    prediction_calibration = check_csv(
        CALIBRATION,
        "prediction_hybrid_calibration_batches.csv",
        1494,
    )

    validate_calibration(prediction_calibration)

    check_csv(
        CALIBRATION,
        "prediction_hybrid_thresholds.csv",
        264,
    )

    normalizers = CALIBRATION / "hybrid_normalizers.joblib"

    assert normalizers.is_file()
    assert normalizers.stat().st_size > 0

    print("[OK] Hybrid normalizers")

    print("\n4. MONITORING RESULTS")

    detection = check_csv(
        METRICS,
        "monitoring_test_batches.csv",
        4608,
    )

    validate_detection(detection)

    check_csv(
        METRICS,
        "monitoring_warning_results.csv",
    )

    monitoring = check_csv(
        METRICS,
        "monitoring_comparison_summary.csv",
        696,
    )

    validate_range(
        monitoring,
        [
            "warning_precision",
            "warning_recall",
            "warning_f1",
            "false_warning_rate",
            "warning_auroc",
            "warning_average_precision",
        ],
    )

    for filename in [
        "monitoring_by_condition.csv",
        "monitoring_by_prevalence.csv",
        "monitoring_detailed_summary.csv",
    ]:

        check_csv(METRICS, filename)

    print("[OK] Monitoring metric ranges")

    print("\n5. RELIABILITY QUADRANT ANALYSIS")

    for filename in [
        "reliability_quadrant_batches.csv",
        "reliability_quadrant_summary.csv",
        "reliability_quadrant_by_condition.csv",
        "reliability_quadrant_by_prevalence.csv",
        "reliability_quadrant_detailed.csv",
    ]:

        check_csv(METRICS, filename)

    print("\n6. MULTI-SEED EXPERIMENTS")

    seeds = check_csv(
        METRICS,
        "multiseed_monitoring_results.csv",
        3480,
    )

    validate_coverage(seeds)

    multi_detection = check_csv(
        METRICS,
        "multiseed_detection_results.csv",
        23040,
    )

    validate_detection(multi_detection)
    validate_coverage(multi_detection)

    check_csv(
        METRICS,
        "multiseed_monitoring_statistics.csv",
        696,
    )

    check_csv(
        METRICS,
        "multiseed_by_condition.csv",
        12180,
    )

    check_csv(
        METRICS,
        "multiseed_by_prevalence.csv",
        19140,
    )

    print("\n7. NUMERICAL REPRODUCIBILITY")

    discrepancies = (
        METRICS / "multiseed_numerical_discrepancies.csv"
    )

    if discrepancies.exists():

        df = pd.read_csv(discrepancies)

        print(f"Documented discrepancies: {len(df)}")

        if "absolute_difference" in df.columns:

            print(
                "Maximum absolute difference:",
                df["absolute_difference"].max(),
            )

        print("[OK] Numerical discrepancies documented")

    else:

        print("[INFO] No discrepancy report found")

    print("\n8. PAIRED STATISTICAL COMPARISONS")

    check_csv(
        METRICS,
        "paired_monitoring_comparison.csv",
        5376,
    )

    check_csv(
        METRICS,
        "paired_seed_differences.csv",
        26880,
    )

    print("\n9. ACADEMIC FIGURES")

    validate_figures()

    print("\n" + "=" * 70)
    print("ALL FINAL RELIABILITY VALIDATION CHECKS PASSED")
    print("=" * 70)


if __name__ == "__main__":

    main()