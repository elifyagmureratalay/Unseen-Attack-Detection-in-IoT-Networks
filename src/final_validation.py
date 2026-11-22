import numpy as np
import pandas as pd

from config import (
    ROOT_DIR,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
)

MODELS = [
    "RandomForest",
    "XGBoost",
    "IsolationForest",
]

FAMILIES = ["Mirai", "Recon", "Web"]

METRICS_DIR = RESULTS_DIR / "metrics"


def check_file(path):

    assert path.is_file(), f"Missing file: {path}"
    assert path.stat().st_size > 0, f"Empty file: {path}"

    print(f"[OK] {path.relative_to(ROOT_DIR)}")


def check_models():

    for model in MODELS:

        check_file(
            ROOT_DIR / "models" / "standard"
            / f"{model}.joblib"
        )

        for family in FAMILIES:

            check_file(
                ROOT_DIR / "models" / "loafo"
                / family / f"{model}.joblib"
            )


def check_results():

    expected_results = {
        "standard_detection_results.csv": 3,
        "standard_detection_by_family.csv": 21,
        "loafo_results.csv": 9,
        "known_vs_unseen_comparison.csv": 9,
        "ks_monitoring_results.csv": 9,
        "ks_extended_results.csv": 9,
        "low_fpr_results.csv": 24,
    }

    for filename, expected_rows in expected_results.items():

        path = METRICS_DIR / filename

        check_file(path)

        df = pd.read_csv(path)

        assert len(df) == expected_rows, (
            f"Unexpected result count: {filename}"
        )

        print(f"     Result rows: {len(df)}")


def check_metric_consistency():

    for filename in [
        "standard_detection_results.csv",
        "loafo_results.csv",
        "low_fpr_results.csv",
    ]:

        df = pd.read_csv(
            METRICS_DIR / filename
        )

        assert np.allclose(
            df["recall"] + df["fnr"],
            1.0,
        )

        for metric in [
            "precision",
            "recall",
            "f1",
            "fpr",
            "fnr",
        ]:

            assert df[metric].between(0, 1).all()

        print(f"[OK] Metrics: {filename}")


def check_figures():

    figures = [
        "01_dataset_distribution",
        "02_standard_detection",
        "03_known_vs_unseen",
        "04_ks_performance_relationship",
        "05_warning_performance",
        "06_low_fpr_recall",
        "07_validation_test_fpr",
    ]

    for figure in figures:

        for extension in ["png", "pdf"]:

            check_file(
                RESULTS_DIR / "figures"
                / f"{figure}.{extension}"
            )


def check_datasets():

    total = 0

    for split in ["train", "validation", "test"]:

        path = PROCESSED_DATA_DIR / f"{split}.parquet"

        check_file(path)

        df = pd.read_parquet(path)

        print(f"     Rows: {len(df):,}")

        total += len(df)

    assert total == 387_711

    print(f"\nTotal dataset rows: {total:,}")


def main():

    print("FINAL PROJECT VALIDATION\n")

    print("\n1. DATASETS")
    check_datasets()

    print("\n2. TRAINED MODELS")
    check_models()

    print("\n3. EXPERIMENT RESULTS")
    check_results()

    print("\n4. METRIC CONSISTENCY")
    check_metric_consistency()

    print("\n5. FIGURES")
    check_figures()

    print("\n" + "=" * 60)
    print("ALL FINAL VALIDATION CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()