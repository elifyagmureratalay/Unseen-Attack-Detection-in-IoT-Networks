from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

csv_files = sorted(DATA_DIR.rglob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found.")

print(f"Total CSV files: {len(csv_files)}")

summary = []

for file in csv_files:
    print("\n" + "=" * 60)
    print(f"File: {file.name}")
    print(f"Attack type: {file.parent.name}")

    df = pd.read_csv(file)

    numeric_df = df.select_dtypes(include="number")

    missing = int(df.isna().sum().sum())
    infinite = int(np.isinf(numeric_df).sum().sum())
    duplicates = int(df.duplicated().sum())

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Missing values: {missing}")
    print(f"Infinite values: {infinite}")
    print(f"Duplicate rows: {duplicates:,}")

    print("\nColumn names:")
    print(df.columns.tolist())

    label_columns = [
        col for col in df.columns
        if col.strip().lower() == "label"
    ]

    if label_columns:
        print("\nLabel distribution:")
        print(df[label_columns[0]].value_counts())
    else:
        print("\nNo label column found.")

    summary.append({
        "file": file.name,
        "attack_type": file.parent.name,
        "rows": len(df),
        "columns": len(df.columns),
        "missing": missing,
        "infinite": infinite,
        "duplicates": duplicates,
    })

summary_df = pd.DataFrame(summary)

print("\n" + "=" * 60)
print("DATASET SUMMARY")
print(summary_df.to_string(index=False))

print(f"\nTotal rows: {summary_df['rows'].sum():,}")

output_dir = DATA_DIR.parents[1] / "results" / "metrics"
output_dir.mkdir(parents=True, exist_ok=True)

summary_df.to_csv(
    output_dir / "pilot_dataset_summary.csv",
    index=False,
)

print("\nDataset summary saved.")