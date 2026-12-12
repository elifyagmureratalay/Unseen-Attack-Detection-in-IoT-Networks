import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, RANDOM_SEED


def main() -> None:
    """Assign whole files or disjoint row ranges to splits by attack type."""

    inventory_path = (
        RESULTS_DIR / "metrics" / "dataset_inventory.csv"
    )

    inventory = pd.read_csv(inventory_path)

    if not inventory["schema_match"].all():
        raise ValueError("Inconsistent CSV schemas.")

    rng = np.random.default_rng(RANDOM_SEED)

    manifest = []

    def add_block(
        row: dict[str, Any], split: str, start: int, end: int
    ) -> None:
        """Record a nonempty, half-open source row interval."""

        if end <= start:
            raise ValueError("Empty data block.")

        manifest.append({
            "attack_family": row["attack_family"],
            "attack_type": row["attack_type"],
            "source_file": row["source_file"],
            "split": split,
            "start_row": start,
            "end_row": end,
            "rows": end - start,
        })

    for attack_type, group in inventory.groupby("attack_type"):

        group = group.sort_values("source_file")

        records = group.to_dict("records")

        order = rng.permutation(len(records))
        records = [records[i] for i in order]

        n_files = len(records)

        if n_files >= 3:

            n_train = max(1, int(n_files * 0.6))
            n_val = max(1, int(n_files * 0.2))

            n_train = min(n_train, n_files - 2)
            n_val = min(n_val, n_files - n_train - 1)

            for i, row in enumerate(records):

                if i < n_train:
                    split = "train"

                elif i < n_train + n_val:
                    split = "validation"

                else:
                    split = "test"

                add_block(
                    row,
                    split,
                    0,
                    int(row["rows"]),
                )

        elif n_files == 2:

            train_file, eval_file = records

            add_block(
                train_file,
                "train",
                0,
                int(train_file["rows"]),
            )

            n = int(eval_file["rows"])
            midpoint = n // 2

            add_block(eval_file, "validation", 0, midpoint)
            add_block(eval_file, "test", midpoint, n)

        else:

            row = records[0]
            n = int(row["rows"])

            train_end = int(n * 0.6)
            val_end = int(n * 0.8)

            add_block(row, "train", 0, train_end)

            add_block(
                row,
                "validation",
                train_end,
                val_end,
            )

            add_block(row, "test", val_end, n)

    manifest_df = pd.DataFrame(manifest)

    output_path = (
        RESULTS_DIR / "metrics" / "split_manifest.csv"
    )

    manifest_df.to_csv(output_path, index=False)

    summary = manifest_df.pivot_table(
        index="attack_family",
        columns="split",
        values="rows",
        aggfunc="sum",
        fill_value=0,
    )

    summary = summary.reindex(
        columns=["train", "validation", "test"]
    )

    summary["total"] = summary.sum(axis=1)

    print("\nSPLIT SUMMARY")
    print(summary.to_string())

    print("\nTOTAL ROWS PER SPLIT")
    print(manifest_df.groupby("split")["rows"].sum())

    assert manifest_df["rows"].sum() == inventory["rows"].sum()

    print(f"\nManifest saved: {output_path}")


if __name__ == "__main__":
    main()
