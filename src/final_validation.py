"""Check saved Phase 1 tables, figures, processed splits and trained models."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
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
SPLIT_ROWS = {"train": 232_627, "validation": 77_575, "test": 77_509}


def check_file(path: Path) -> None:
    """Require a nonempty regular file."""
    assert path.is_file(), f"Missing file: {path}"
    assert path.stat().st_size > 0, f"Empty file: {path}"

    print(f"[OK] {path.relative_to(ROOT_DIR)}")


def _model_files() -> dict[Path, str]:
    models = ROOT_DIR / "models"
    paths = {}
    for model in MODELS:
        filename = f"{model}.joblib"
        standard = models / "standard" / filename
        paths[standard] = "experiments/standard_detection.py"
        for family in FAMILIES:
            loafo = models / "loafo" / family / filename
            paths[loafo] = "experiments/loafo_experiment.py"
    return paths


def _dataset_files() -> dict[Path, str]:
    return {
        PROCESSED_DATA_DIR / f"{split}.parquet": "src/prepare_dataset.py"
        for split in SPLIT_ROWS
    }


def _check_local_files(files: dict[Path, str], skip_gitignored: bool) -> int:
    skipped = 0
    for path, producer in files.items():
        if not path.exists():
            relative = path.relative_to(ROOT_DIR)
            message = f"Missing {relative}. Run python {producer}."
            if not skip_gitignored:
                raise AssertionError(
                    f"{message} Use --skip-gitignored for a partial check."
                )
            print(f"[SKIP] {message}")
            skipped += 1
            continue

        check_file(path)
        if path.suffix == ".parquet":
            expected = SPLIT_ROWS[path.stem]
            rows = len(pd.read_parquet(path))
            assert rows == expected, (
                f"{path.name}: expected {expected}, found {rows}"
            )
            print(f"     Rows: {rows:,}")
    return skipped


def check_models() -> None:
    """Require all standard and held-out family model files."""
    _check_local_files(_model_files(), skip_gitignored=False)


def check_datasets() -> None:
    """Require the reported number of rows in each processed split."""
    _check_local_files(_dataset_files(), skip_gitignored=False)


def _validate_inventory(tables: dict[str, pd.DataFrame]) -> None:
    inventory = tables["dataset_inventory.csv"]
    assert inventory["source_file"].is_unique
    assert inventory["schema_match"].eq(True).all()
    assert inventory["columns"].eq(39).all()
    assert inventory["rows"].sum() == 15_648_122

    for filename, groups in [
        ("family_summary.csv", ["attack_family"]),
        ("attack_type_summary.csv", ["attack_family", "attack_type"]),
    ]:
        expected = inventory.groupby(groups).agg(
            files=("source_file", "size"), rows=("rows", "sum")
        )
        saved = tables[filename].set_index(groups).sort_index()
        pd.testing.assert_frame_equal(saved[["files", "rows"]], expected)

    # The original pilot covered six files. A new inspection may cover all 103.
    pilot = tables["pilot_dataset_summary.csv"]
    paths = inventory["source_file"].str.replace("\\", "/", regex=False)
    by_path = inventory.set_index(paths)
    keys = pilot["attack_type"] + "/" + pilot["file"]
    assert keys.is_unique and keys.isin(paths).all(), "Invalid pilot file IDs"
    for column, inventory_column in {
        "rows": "rows", "columns": "columns", "missing": "missing_values",
        "infinite": "infinite_values", "duplicates": "duplicate_rows",
    }.items():
        expected = by_path.loc[keys, inventory_column]
        assert np.array_equal(pilot[column], expected), column

    manifest = tables["split_manifest.csv"].sort_values(
        ["source_file", "start_row"]
    )
    blocks = manifest.groupby("source_file")
    previous_end = blocks["end_row"].shift(fill_value=0)
    assert manifest["start_row"].eq(previous_end).all(), "Split gap or overlap"
    lengths = manifest["end_row"] - manifest["start_row"]
    assert lengths.eq(manifest["rows"]).all()
    assert manifest["rows"].gt(0).all()
    assert set(manifest["split"]) == set(SPLIT_ROWS)
    assert blocks["end_row"].last().equals(
        inventory.set_index("source_file")["rows"].sort_index()
    ), "Manifest does not cover the inventory"

    sampling = tables["sampling_summary.csv"]
    totals = sampling.groupby("split")["actual_rows"].sum()
    assert totals.to_dict() == SPLIT_ROWS
    assert tables["leakage_audit.csv"]["source_row_overlap"].eq(0).all()
    print("[OK] Inventory, split coverage, sampling and source row audit")


def _validate_ks(batches: pd.DataFrame, summary: pd.DataFrame) -> None:
    if "split" in batches:
        batches = batches.loc[batches["split"] == "test"]
    keys = ["held_out_family", "model"]
    groups = batches.groupby(keys)
    saved = summary.set_index(keys).sort_index()
    assert groups.size().equals(saved["test_batches"])
    assert groups["warning"].sum().equals(saved["warnings"])
    assert groups["degraded"].sum().equals(saved["degraded_batches"])
    for key, group in groups:
        # Negative rho links larger KS scores to lower balanced accuracy.
        rho = group["ks_score"].corr(
            group["balanced_accuracy"], method="spearman"
        )
        assert np.isclose(rho, saved.at[key, "spearman_correlation"]), key
    print("[OK] KS batch counts, warnings, degradation and correlations")


def check_results() -> None:
    """Validate 17 Phase 1 CSVs and cross-check their summaries."""
    expected_results = {
        "dataset_inventory.csv": 103,
        "pilot_dataset_summary.csv": None,
        "attack_type_summary.csv": 34,
        "family_summary.csv": 8,
        "split_manifest.csv": 135,
        "sampling_summary.csv": 24,
        "leakage_audit.csv": 3,
        "standard_detection_results.csv": 3,
        "standard_detection_by_family.csv": 21,
        "loafo_results.csv": 9,
        "known_vs_unseen_comparison.csv": 9,
        "ks_monitoring_results.csv": 9,
        "ks_batch_results.csv": 702,
        "ks_extended_results.csv": 9,
        "ks_extended_batches.csv": 486,
        "low_fpr_results.csv": 24,
        "low_fpr_by_family.csv": 60,
    }

    tables = {}
    for filename, expected_rows in expected_results.items():
        path = METRICS_DIR / filename
        check_file(path)
        df = pd.read_csv(path)
        assert not df.empty, f"No rows in {filename}"
        if expected_rows is not None:
            assert len(df) == expected_rows, (
                f"{filename}: expected {expected_rows}, found {len(df)}"
            )
        tables[filename] = df
        print(f"     Result rows: {len(df)}")

    _validate_inventory(tables)
    paired = tables["known_vs_unseen_comparison.csv"]
    assert not paired.duplicated(["attack_family", "model"]).any()
    assert paired["paired_samples"].gt(0).all()
    for metric in ("recall", "f1"):
        known = paired[f"known_{metric}"]
        unseen = paired[f"unseen_{metric}"]
        assert known.between(0, 1).all() and unseen.between(0, 1).all()
        assert np.allclose(known - unseen, paired[f"{metric}_drop"]), metric

    low_fpr = tables["low_fpr_results.csv"]
    constrained = low_fpr[low_fpr["threshold_method"] == "fpr_5_percent"]
    assert len(constrained) == 12
    assert constrained["validation_fpr"].between(0, 0.05).all()
    _validate_ks(
        tables["ks_batch_results.csv"], tables["ks_monitoring_results.csv"]
    )
    _validate_ks(
        tables["ks_extended_batches.csv"], tables["ks_extended_results.csv"]
    )
    for filename in [
        "standard_detection_by_family.csv", "low_fpr_by_family.csv"
    ]:
        df = tables[filename]
        assert df["recall"].between(0, 1).all(), filename
        assert np.allclose(df["recall"] + df["fnr"], 1.0), filename


def check_metric_consistency() -> None:
    """Compare aggregate detection metrics with confusion counts."""
    for filename in [
        "standard_detection_results.csv",
        "loafo_results.csv",
        "low_fpr_results.csv",
    ]:

        df = pd.read_csv(METRICS_DIR / filename)

        tp, tn, fp, fn = (df[key] for key in ["tp", "tn", "fp", "fn"])
        expected = {
            "accuracy": (tp + tn) / (tp + tn + fp + fn),
            "precision": (tp / (tp + fp)).fillna(0),
            "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn),
            "fpr": fp / (fp + tn),
            "fnr": fn / (tp + fn),
        }
        for metric, values in expected.items():
            assert df[metric].between(0, 1).all(), f"{filename}: {metric}"
            assert np.allclose(df[metric], values), f"{filename}: {metric}"

        print(f"[OK] Metrics: {filename}")


def check_figures() -> None:
    """Check the PNG and PDF headers of all seven Phase 1 figures."""
    figures = [
        "01_dataset_distribution",
        "02_standard_detection",
        "03_known_vs_unseen",
        "04_ks_performance_relationship",
        "05_warning_performance",
        "06_low_fpr_recall",
        "07_validation_test_fpr",
    ]

    headers = {"png": b"\x89PNG\r\n\x1a\n", "pdf": b"%PDF-"}
    for figure in figures:
        for extension, signature in headers.items():
            path = RESULTS_DIR / "figures" / f"{figure}.{extension}"
            check_file(path)
            with path.open("rb") as stream:
                header = stream.read(len(signature))
                assert header == signature, f"Invalid header: {path}"


def main() -> None:
    """Run strict validation or skip only absent local splits and models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-gitignored",
        action="store_true",
        help="Skip only missing processed splits and trained models.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Validation requires assertions. Run Python without -O.")

    print("FINAL PROJECT VALIDATION\n")

    print("\n1. DATASETS")
    skipped = _check_local_files(_dataset_files(), args.skip_gitignored)

    print("\n2. TRAINED MODELS")
    skipped += _check_local_files(_model_files(), args.skip_gitignored)

    print("\n3. EXPERIMENT RESULTS")
    check_results()

    print("\n4. METRIC CONSISTENCY")
    check_metric_consistency()

    print("\n5. FIGURES")
    check_figures()

    print("\n" + "=" * 60)
    if skipped:
        print(f"AVAILABLE CHECKS PASSED ({skipped} local files skipped)")
    else:
        print("ALL FINAL VALIDATION CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
