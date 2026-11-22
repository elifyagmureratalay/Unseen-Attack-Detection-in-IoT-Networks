"""
Data loading and leakage controls for reliability experiments.
"""

import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR

from data_loader import (
    load_experiment_data,
    remove_overlap,
    feature_hashes,
)

from reliability_config import (
    HELD_OUT_FAMILIES,
    PRIMARY_SEED,
    VALIDATION_ROLE_RATIOS,
)


def split_validation(validation, seed=PRIMARY_SEED):
    """
    Split validation into non-overlapping contiguous
    source-row blocks within each source file.
    """

    roles = {
        role: []
        for role in VALIDATION_ROLE_RATIOS
    }

    role_names = list(roles)
    ratios = list(VALIDATION_ROLE_RATIOS.values())

    rng = np.random.default_rng(seed)

    for _, group in validation.groupby(
        "source_file",
        sort=True,
    ):
        group = group.sort_values("source_row")

        boundaries = [
            0,
            int(len(group) * ratios[0]),
            int(len(group) * sum(ratios[:2])),
            len(group),
        ]

        blocks = [
            group.iloc[boundaries[i]:boundaries[i + 1]]
            for i in range(3)
        ]

        # Reverse block order for some source files,
        # while retaining contiguous row blocks.

        if rng.random() < 0.5:
            group = group.iloc[::-1]

            blocks = [
                group.iloc[
                    boundaries[i]:boundaries[i + 1]
                ]
                for i in range(3)
            ]

        for role, block in zip(role_names, blocks):
            roles[role].append(block)

    return {
        role: pd.concat(
            parts,
            ignore_index=True,
        )
        for role, parts in roles.items()
    }


def load_reliability_data(
    held_out_family,
    seed=PRIMARY_SEED,
):

    if held_out_family not in HELD_OUT_FAMILIES:
        raise ValueError(
            f"Invalid held-out family: {held_out_family}"
        )

    data = load_experiment_data(
        held_out_family=held_out_family
    )

    train = data["train"]
    validation = data["validation"]
    features = data["features"]

    validation_roles = split_validation(
        validation,
        seed=seed,
    )

    # Remove exact feature overlap between validation roles.

    references = [train]
    role_overlap_audit = {}

    for role, frame in validation_roles.items():

        reference = pd.concat(
            references,
            ignore_index=True,
        )

        filtered, removed = remove_overlap(
            reference,
            frame,
            features,
        )

        validation_roles[role] = filtered
        role_overlap_audit[role] = removed

        references.append(filtered)

    # Load all test families for known, unseen and mixed
    # traffic experiments.

    test = pd.read_parquet(
        PROCESSED_DATA_DIR / "test.parquet"
    )

    test, removed_train = remove_overlap(
        train,
        test,
        features,
    )

    test, removed_val = remove_overlap(
        validation,
        test,
        features,
    )

    # Verify held-out family exclusion.

    assert held_out_family not in set(
        train["attack_family"]
    )

    for role, frame in validation_roles.items():

        assert len(frame) > 0

        assert held_out_family not in set(
            frame["attack_family"]
        ), f"Unseen family detected in {role}"

    # Verify feature schema.

    assert len(features) == 39

    # Check row IDs and exact feature overlap.

    partitions = {
        "train": train,
        **validation_roles,
        "test": test,
    }

    previous_ids = set()
    previous_hashes = set()

    for name, frame in partitions.items():

        row_ids = set(zip(
            frame["source_file"],
            frame["source_row"],
        ))

        hashes = set(
            feature_hashes(frame, features)
        )

        assert len(row_ids) == len(frame)

        assert not previous_ids.intersection(
            row_ids
        ), f"Source-row leakage in {name}"

        assert not previous_hashes.intersection(
            hashes
        ), f"Feature overlap in {name}"

        previous_ids.update(row_ids)
        previous_hashes.update(hashes)

    return {
        "train": train,
        "validation_roles": validation_roles,
        "test": test,
        "features": features,
        "held_out_family": held_out_family,
        "overlap_audit": {
            **data["overlap_audit"],
            "validation_role_overlap_removed": (
                role_overlap_audit
            ),
            "full_test_overlap_removed_train": (
                removed_train
            ),
            "full_test_overlap_removed_validation": (
                removed_val
            ),
        },
    }