import sys
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    RAW_DATA_DIR,
    RESULTS_DIR,
    ATTACK_TYPE_TO_FAMILY,
)


def main() -> None:
    """Inventory CSV schemas and quality counts by file, type and family."""

    files = sorted(RAW_DATA_DIR.rglob("*.csv"))

    if not files:
        raise FileNotFoundError("No CSV files found.")

    print(f"Total CSV files: {len(files)}")

    inventory = []
    reference_columns = None
    detected_types = set()

    for index, file in enumerate(files, start=1):

        folder_name = file.parent.name

        attack_type = next(
            (
                name
                for name in ATTACK_TYPE_TO_FAMILY
                if name.casefold() == folder_name.casefold()
            ),
            None,
        )

        if attack_type is None:
            raise ValueError(
                f"Unknown attack type: {folder_name}"
            )

        attack_family = ATTACK_TYPE_TO_FAMILY[attack_type]
        detected_types.add(attack_type)

        print(
            f"[{index}/{len(files)}] "
            f"{attack_type}/{file.name}"
        )

        df = pd.read_csv(file)

        columns = df.columns.tolist()

        if reference_columns is None:
            reference_columns = columns

        schema_match = columns == reference_columns

        numeric_df = df.select_dtypes(include="number")

        missing = int(df.isna().sum().sum())
        infinite = int(np.isinf(numeric_df).sum().sum())
        duplicates = int(df.duplicated().sum())

        inventory.append({
            "attack_type": attack_type,
            "attack_family": attack_family,
            "label": int(attack_family != "Benign"),
            "source_file": str(file.relative_to(RAW_DATA_DIR)),
            "rows": len(df),
            "columns": len(columns),
            "schema_match": schema_match,
            "missing_values": missing,
            "infinite_values": infinite,
            "duplicate_rows": duplicates,
            "size_mb": round(file.stat().st_size / 1024**2, 2),
        })

        del df, numeric_df

    inventory_df = pd.DataFrame(inventory)

    family_summary = (
        inventory_df
        .groupby("attack_family")
        .agg(
            files=("source_file", "count"),
            attack_types=("attack_type", "nunique"),
            rows=("rows", "sum"),
            missing_values=("missing_values", "sum"),
            infinite_values=("infinite_values", "sum"),
            duplicate_rows=("duplicate_rows", "sum"),
        )
        .reset_index()
    )

    type_summary = (
        inventory_df
        .groupby(["attack_family", "attack_type"])
        .agg(
            files=("source_file", "count"),
            rows=("rows", "sum"),
        )
        .reset_index()
    )

    expected_types = set(ATTACK_TYPE_TO_FAMILY)
    missing_types = expected_types - detected_types

    output_dir = RESULTS_DIR / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    inventory_df.to_csv(
        output_dir / "dataset_inventory.csv",
        index=False,
    )

    family_summary.to_csv(
        output_dir / "family_summary.csv",
        index=False,
    )

    type_summary.to_csv(
        output_dir / "attack_type_summary.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("FAMILY SUMMARY")
    print(family_summary.to_string(index=False))

    print("\n" + "=" * 60)
    print("ATTACK TYPE SUMMARY")
    print(type_summary.to_string(index=False))

    print("\n" + "=" * 60)
    print(f"Total rows: {inventory_df['rows'].sum():,}")
    print(f"Detected attack types: {len(detected_types)}")
    print(f"Missing attack types: {sorted(missing_types)}")
    print(f"All schemas match: {inventory_df['schema_match'].all()}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
