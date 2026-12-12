import sys
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    METADATA_COLUMNS,
)


def feature_hashes(df: pd.DataFrame, feature_columns: list[str]) -> pd.Series:
    """Hash float64 feature vectors independently of row IDs and labels."""

    return pd.util.hash_pandas_object(
        df[feature_columns].astype("float64"),
        index=False,
    )


def main() -> None:
    """Check schemas, labels and row IDs, then report pairwise overlap."""

    datasets = {}

    feature_columns = None

    for split in ["train", "validation", "test"]:

        path = (
            PROCESSED_DATA_DIR
            / f"{split}.parquet"
        )

        df = pd.read_parquet(path)

        features = [
            col for col in df.columns
            if col not in METADATA_COLUMNS
        ]

        if feature_columns is None:
            feature_columns = features

        assert features == feature_columns, (
            "Feature schemas do not match."
        )

        assert len(features) == 39

        assert df[features].isna().sum().sum() == 0

        assert np.isfinite(
            df[features].to_numpy()
        ).all()

        expected_labels = (
            df["attack_family"] != "Benign"
        ).astype(int)

        assert (
            df["label"] == expected_labels
        ).all()

        assert not df.duplicated(
            subset=["source_file", "source_row"]
        ).any()

        datasets[split] = df

        print(f"\n{split.upper()}")

        print(f"Rows: {len(df):,}")
        print(f"Features: {len(features)}")

        print("\nBinary label distribution:")
        print(df["label"].value_counts())

        constant_features = [
            col for col in features
            if df[col].nunique() <= 1
        ]

        print(
            f"\nConstant features: "
            f"{constant_features}"
        )

    print("\n" + "=" * 60)
    print("CROSS-SPLIT LEAKAGE AUDIT")

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    summary = []

    for first, second in pairs:

        df1 = datasets[first]
        df2 = datasets[second]

        ids1 = set(zip(
            df1["source_file"],
            df1["source_row"],
        ))

        ids2 = set(zip(
            df2["source_file"],
            df2["source_row"],
        ))

        source_overlap = len(ids1 & ids2)

        hashes1 = feature_hashes(
            df1, feature_columns
        )

        hashes2 = feature_hashes(
            df2, feature_columns
        )

        common_hashes = (
            set(hashes1) & set(hashes2)
        )

        overlap_rows = int(
            hashes2.isin(common_hashes).sum()
        )

        overlap_rate = (
            overlap_rows / len(df2)
        )

        shared_files = len(
            set(df1["source_file"])
            & set(df2["source_file"])
        )

        print(f"\n{first} vs {second}")

        print(
            f"Source row overlap: "
            f"{source_overlap}"
        )

        print(
            f"Shared source files: "
            f"{shared_files}"
        )

        print(
            f"Matching feature hashes: "
            f"{len(common_hashes):,}"
        )

        print(
            f"Matching rows in {second}: "
            f"{overlap_rows:,}"
        )

        print(
            f"Overlap rate: "
            f"{overlap_rate:.4%}"
        )

        assert source_overlap == 0, (
            "Source row leakage detected."
        )

        summary.append({
            "first_split": first,
            "second_split": second,
            "source_row_overlap": source_overlap,
            "shared_source_files": shared_files,
            "matching_feature_hashes": len(
                common_hashes
            ),
            "matching_rows": overlap_rows,
            "overlap_rate": overlap_rate,
        })

    output_path = (
        RESULTS_DIR / "metrics"
        / "leakage_audit.csv"
    )

    pd.DataFrame(summary).to_csv(
        output_path,
        index=False,
    )

    print("\nAll structural checks passed.")
    print(f"Audit saved to: {output_path}")


if __name__ == "__main__":
    main()
