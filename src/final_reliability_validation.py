"""Check saved reliability results, calibration artifacts and figures."""

import argparse
from collections.abc import Iterable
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

MONITOR_KEYS = [
    "held_out_family", "model", "threshold_method",
    "degradation_target", "monitoring_method", "warning_strategy",
]
WARNING_METRICS = [
    "warning_precision", "warning_recall", "warning_f1",
    "false_warning_rate", "warning_auroc", "warning_average_precision",
    "degradation_prevalence",
]
LOCAL_TABLES = {
    "monitoring_warning_results.csv": (
        "experiments/monitoring_comparison.py", 172_608,
    ),
    "reliability_quadrant_batches.csv": (
        "experiments/reliability_quadrant_analysis.py", 136_896,
    ),
}


def check_csv(
    directory: Path,
    filename: str,
    expected_rows: int | None = None,
) -> pd.DataFrame:
    """Read a required nonempty table and optionally check its row count."""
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


def _check_local_tables(skip_gitignored: bool) -> int:
    missing = {}
    for name, (producer, _) in LOCAL_TABLES.items():
        if not (METRICS / name).exists():
            missing[name] = f"Missing {name}. Run python {producer}."
    if missing and not skip_gitignored:
        raise AssertionError(
            "\n".join(missing.values())
            + "\nUse --skip-gitignored for a partial check."
        )
    for message in missing.values():
        print(f"[SKIP] {message}")

    for name, (_, rows) in LOCAL_TABLES.items():
        if name in missing:
            continue
        df = check_csv(METRICS, name, rows)
        assert df["degraded"].isin([0, 1]).all(), name
        assert df["warning"].isin([0, 1]).all(), name
        if name == "reliability_quadrant_batches.csv":
            # Q1 to Q4 encode (degraded, warning) as 00, 01, 10 and 11.
            expected = 1 + 2 * df["degraded"] + df["warning"]
            labels = "Q" + expected.astype(int).astype(str)
            assert df["quadrant"].eq(labels).all(), name
    return len(missing)


def validate_detection(df: pd.DataFrame) -> None:
    """Recompute batch metrics and verify undefined benign-only outcomes."""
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


def validate_importance(df: pd.DataFrame) -> None:
    """Check that each family and model has 39 normalized feature weights."""
    assert not df.duplicated(["held_out_family", "model", "feature"]).any()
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


def validate_calibration(df: pd.DataFrame) -> None:
    """Check reported held-out attack counts in validation batches."""
    assert df["unseen_attack_count"].eq(0).all()

    print("[OK] No unseen attacks in calibration")


def validate_range(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Check that defined rates and scores lie in the unit interval."""
    for column in columns:
        assert column in df, f"Missing metric: {column}"
        values = df[column].dropna()

        assert np.isfinite(values).all()

        assert values.between(
            -1e-8, 1 + 1e-8
        ).all(), f"Invalid range: {column}"


def validate_coverage(df: pd.DataFrame) -> None:
    """Check coverage of the configured families, models and batch seeds."""
    assert set(df["held_out_family"]) == FAMILIES
    assert set(df["model"]) == MODELS
    assert set(df["seed"]) == SEEDS

    print("[OK] Experimental coverage")


def _validate_reproducibility(
    monitoring: pd.DataFrame,
    seeds: pd.DataFrame,
    detection: pd.DataFrame,
    multi_detection: pd.DataFrame,
) -> None:
    batch_keys = ["held_out_family", "model", "threshold_method", "batch_id"]
    columns = ["tp", "tn", "fp", "fn", "ba_degraded", "fpr_degraded"]
    repeated_batches = multi_detection.loc[multi_detection["seed"] == 42]
    pd.testing.assert_frame_equal(
        detection.set_index(batch_keys)[columns].sort_index(),
        repeated_batches.set_index(batch_keys)[columns].sort_index(),
        check_exact=True,
    )
    compared = monitoring.merge(
        seeds.loc[seeds["seed"] == 42],
        on=MONITOR_KEYS,
        suffixes=("_original", "_repeated"),
        validate="one_to_one",
    )
    assert len(compared) == len(monitoring)
    for metric in WARNING_METRICS:
        assert np.allclose(
            compared[f"{metric}_original"],
            compared[f"{metric}_repeated"],
            equal_nan=True,
        ), f"Unexpected seed-42 change in {metric}"

    original = "spearman_correlation_original"
    repeated = "spearman_correlation_repeated"
    changed = ~np.isclose(
        compared[original], compared[repeated], equal_nan=True
    )
    diagnostics = METRICS / "reproducibility_diagnostics"
    report = "multiseed_numerical_discrepancies.csv"
    if not changed.any():
        print("[OK] No seed-42 metric discrepancies")
        # A clean rerun leaves any earlier diagnostic files in place.
        if (METRICS / report).exists() or diagnostics.exists():
            print("[INFO] Archived diagnostics excluded from this clean run.")
        return

    columns = MONITOR_KEYS + [original, repeated]
    expected = compared.loc[changed, columns].copy()
    difference = expected[original] - expected[repeated]
    expected["absolute_difference"] = difference.abs()
    saved = check_csv(METRICS, report, 4)
    pd.testing.assert_frame_equal(
        expected.set_index(MONITOR_KEYS).sort_index(),
        saved.set_index(MONITOR_KEYS).sort_index(),
    )
    for column, value in {
        "held_out_family": "Recon",
        "model": "RandomForest",
        "threshold_method": "max_f1",
        "monitoring_method": "margin_ks",
    }.items():
        assert saved[column].eq(value).all(), (
            f"Unexpected discrepancy in {column}"
        )
    print("Maximum absolute difference:", saved["absolute_difference"].max())

    for filename, source in [
        ("multiseed_monitoring_results.csv", seeds),
        ("multiseed_detection_results.csv", multi_detection),
        ("seed42_comparison.csv", compared),
    ]:
        diagnostic = check_csv(diagnostics, filename, len(source))
        pd.testing.assert_frame_equal(source, diagnostic)
    print("[OK] Seed-42 discrepancies agree with the saved diagnostics")


def validate_figures() -> None:
    """Check PNG and PDF file headers for figures 08 through 15."""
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


def main() -> None:
    """Run strict validation or explicitly skip absent local batch tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-gitignored",
        action="store_true",
        help="Skip only missing warning and quadrant batch CSVs.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Validation requires assertions. Run Python without -O.")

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

    skipped = _check_local_tables(args.skip_gitignored)

    monitoring = check_csv(
        METRICS,
        "monitoring_comparison_summary.csv",
        696,
    )

    validate_range(monitoring, WARNING_METRICS)

    for filename, rows in [
        ("monitoring_by_condition.csv", 2436),
        ("monitoring_by_prevalence.csv", 3828),
        ("monitoring_detailed_summary.csv", 10788),
    ]:
        validate_range(check_csv(METRICS, filename, rows), WARNING_METRICS)

    print("[OK] Monitoring metric ranges")

    print("\n5. RELIABILITY QUADRANT ANALYSIS")

    for filename, rows in [
        ("reliability_quadrant_summary.csv", 552),
        ("reliability_quadrant_by_condition.csv", 1932),
        ("reliability_quadrant_by_prevalence.csv", 3036),
        ("reliability_quadrant_detailed.csv", 8556),
    ]:
        quadrants = check_csv(METRICS, filename, rows)
        counts = quadrants[[
            "stable_batches", "harmless_shift_batches",
            "silent_failure_batches", "harmful_shift_batches",
        ]]
        totals = counts.sum(axis=1)
        observed = counts.gt(0).sum(axis=1)
        assert totals.eq(quadrants["total_batches"]).all(), filename
        assert observed.eq(quadrants["quadrants_observed"]).all(), filename

    print("\n6. MULTI-SEED EXPERIMENTS")

    seeds = check_csv(
        METRICS,
        "multiseed_monitoring_results.csv",
        3480,
    )

    validate_coverage(seeds)
    validate_range(seeds, WARNING_METRICS)
    assert not seeds.duplicated(MONITOR_KEYS + ["seed"]).any()
    assert seeds.groupby(MONITOR_KEYS).size().eq(len(SEEDS)).all()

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

    _validate_reproducibility(monitoring, seeds, detection, multi_detection)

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
    if skipped:
        print(f"AVAILABLE CHECKS PASSED ({skipped} local files skipped)")
    else:
        print("ALL FINAL RELIABILITY VALIDATION CHECKS PASSED")
    print("=" * 70)


if __name__ == "__main__":

    main()
