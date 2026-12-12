import sys
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    RANDOM_SEED,
    SAMPLE_TARGETS,
    SPLIT_RATIOS,
)


_Key = TypeVar("_Key", str, int)


def allocate_samples(
    capacities: dict[_Key, int], target: int
) -> dict[_Key, int]:
    """Share a target across types or blocks, respecting each capacity."""

    allocations = {
        key: 0 for key in capacities
    }

    remaining = min(target, sum(capacities.values()))

    while remaining > 0:

        active = [
            key for key in capacities
            if allocations[key] < capacities[key]
        ]

        if not active:
            break

        share = max(1, remaining // len(active))

        for key in active:

            amount = min(
                share,
                capacities[key] - allocations[key],
                remaining,
            )

            allocations[key] += amount
            remaining -= amount

            if remaining == 0:
                break

    return allocations


def load_block(row: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Clean a manifest block and return its rows and feature names.

    Source row IDs retain the original zero-based CSV record positions
    after nonfinite rows and duplicate feature vectors are removed.
    """

    file_path = RAW_DATA_DIR / row["source_file"]

    df = pd.read_csv(file_path)

    start = int(row["start_row"])
    end = int(row["end_row"])

    df = df.iloc[start:end].copy()

    feature_columns = df.columns.tolist()

    df = df.apply(pd.to_numeric, errors="coerce")

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    df = df.dropna()
    df = df.drop_duplicates(subset=feature_columns)

    df["source_row"] = df.index
    df["source_file"] = row["source_file"]
    df["attack_type"] = row["attack_type"]
    df["attack_family"] = row["attack_family"]
    df["label"] = int(
        row["attack_family"] != "Benign"
    )

    return df, feature_columns


def main() -> None:
    """Sample manifest blocks and write Parquet splits and family counts."""

    manifest_path = (
        RESULTS_DIR / "metrics"
        / "split_manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    rng = np.random.default_rng(RANDOM_SEED)

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = []
    reference_features = None

    for split, ratio in SPLIT_RATIOS.items():

        print(f"\nPreparing split: {split}")

        split_manifest = manifest[
            manifest["split"] == split
        ]

        split_parts = []

        for family, family_group in (
            split_manifest.groupby("attack_family")
        ):

            family_target = int(
                SAMPLE_TARGETS[family] * ratio
            )

            capacities = (
                family_group.groupby("attack_type")["rows"]
                .sum()
                .to_dict()
            )

            type_targets = allocate_samples(
                capacities,
                family_target,
            )

            family_parts = []

            for attack_type, type_group in (
                family_group.groupby("attack_type")
            ):

                type_target = type_targets[attack_type]

                type_parts = []

                blocks = type_group.to_dict("records")

                block_capacities = {
                    i: int(row["rows"])
                    for i, row in enumerate(blocks)
                }

                block_targets = allocate_samples(
                    block_capacities,
                    type_target,
                )

                for i, row in enumerate(blocks):

                    df, features = load_block(row)

                    if reference_features is None:
                        reference_features = features

                    if features != reference_features:
                        raise ValueError(
                            "Feature schema mismatch."
                        )

                    sample_size = min(
                        block_targets[i],
                        len(df),
                    )

                    if sample_size == 0:
                        continue

                    sampled = df.sample(
                        n=sample_size,
                        random_state=int(
                            rng.integers(0, 2**32 - 1)
                        ),
                    )

                    type_parts.append(sampled)

                if not type_parts:
                    continue

                type_df = pd.concat(
                    type_parts,
                    ignore_index=True,
                )

                type_df = type_df.drop_duplicates(subset=reference_features)

                family_parts.append(type_df)

                print(
                    f"  {attack_type:30} "
                    f"target={type_target:6,} "
                    f"actual={len(type_df):6,}"
                )

            if not family_parts:
                continue

            family_df = pd.concat(
                family_parts,
                ignore_index=True,
            )

            split_parts.append(family_df)

            summary.append({
                "split": split,
                "attack_family": family,
                "target_rows": family_target,
                "actual_rows": len(family_df),
            })

        if not split_parts:
            raise RuntimeError(
                f"No samples for split: {split}"
            )

        split_df = pd.concat(
            split_parts,
            ignore_index=True,
        )

        split_df = split_df.sample(
            frac=1,
            random_state=RANDOM_SEED,
        ).reset_index(drop=True)

        output_path = (
            PROCESSED_DATA_DIR
            / f"{split}.parquet"
        )

        split_df.to_parquet(
            output_path,
            index=False,
        )

        print(
            f"\nSaved {split}: "
            f"{len(split_df):,} rows"
        )

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        RESULTS_DIR / "metrics"
        / "sampling_summary.csv",
        index=False,
    )

    print("\nSAMPLING SUMMARY")
    print(summary_df.to_string(index=False))

    print(
        f"\nTotal sampled rows: "
        f"{summary_df['actual_rows'].sum():,}"
    )


if __name__ == "__main__":
    main()
