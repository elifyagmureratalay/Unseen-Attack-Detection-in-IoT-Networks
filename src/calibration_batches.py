"""
Family-controlled validation batches for reliability calibration.

Held-out attack families are strictly excluded.
"""

import numpy as np
import pandas as pd

from src.reliability_config import (
    BATCH_SIZE,
    PRIMARY_SEED,
    ATTACK_PREVALENCE_LEVELS,
)

from src.batch_generator import TrafficBatch, make_traffic_batches


CALIBRATION_BATCHES_PER_FAMILY = 2

BASELINE_PREVALENCE = 0.30


def make_calibration_batches(
    validation: pd.DataFrame,
    held_out_family: str,
    prevalence: float,
    seed: int = PRIMARY_SEED,
) -> list[TrafficBatch]:
    """Sample disjoint validation batches at one attack prevalence.

    Reject any held-out family rows. At zero prevalence the benign pool
    limits the batch count. Otherwise each batch contains one known family.
    """

    if held_out_family in set(
        validation["attack_family"]
    ):
        raise ValueError(
            "Held-out family detected in calibration data."
        )

    families = sorted(
        set(validation["attack_family"])
        - {"Benign"}
    )

    benign = validation[
        validation["label"] == 0
    ]

    n_batches = (
        len(families)
        * CALIBRATION_BATCHES_PER_FAMILY
    )

    # Benign-only monitoring is evaluated separately.


    if prevalence == 0:

        available_batches = len(benign) // BATCH_SIZE

        benign_batch_count = min(
            n_batches,
            available_batches,
        )

        if benign_batch_count == 0:
            raise ValueError(
                "Insufficient benign calibration samples."
            )

        batches = make_traffic_batches(
            df=benign,
            held_out_family=held_out_family,
            prevalence=0,
            condition="known",
            n_batches=benign_batch_count,
            seed=seed,
        )

        for item in batches:
            item["calibration_family"] = "Benign"

        return batches

    rng = np.random.default_rng(seed)

    benign = benign.iloc[
        rng.permutation(len(benign))
    ].reset_index(drop=True)

    attack_count = round(
        BATCH_SIZE * prevalence
    )

    benign_count = BATCH_SIZE - attack_count

    benign_per_family = (
        benign_count
        * CALIBRATION_BATCHES_PER_FAMILY
    )

    required_benign = (
        benign_per_family
        * len(families)
    )

    if required_benign > len(benign):
        raise ValueError(
            f"Insufficient benign records: "
            f"{required_benign} required, "
            f"{len(benign)} available."
        )

    all_batches = []

    for i, family in enumerate(families):

        attacks = validation[
            validation["attack_family"] == family
        ]

        start = i * benign_per_family
        end = start + benign_per_family

        family_pool = pd.concat([
            benign.iloc[start:end],
            attacks,
        ], ignore_index=True)

        batches = make_traffic_batches(
            df=family_pool,
            held_out_family=held_out_family,
            prevalence=prevalence,
            condition="known",
            n_batches=(
                CALIBRATION_BATCHES_PER_FAMILY
            ),
            seed=seed + i,
        )

        for item in batches:

            item["calibration_family"] = family

            item["batch_id"] = (
                f"cal_{family}_"
                + item["batch_id"]
            )

            item["seed"] = seed

            all_batches.append(item)

    # Check uniqueness across all attack families
    # within this prevalence scenario.

    seen_ids = set()

    for item in all_batches:

        batch = item["data"]

        row_ids = set(zip(
            batch["source_file"],
            batch["source_row"],
        ))

        assert not seen_ids.intersection(
            row_ids
        ), "Calibration batch overlap."

        seen_ids.update(row_ids)

        assert held_out_family not in set(
            batch["attack_family"]
        )

    assert len(all_batches) == n_batches

    return all_batches


def make_monitor_calibration_batches(
    validation: pd.DataFrame,
    held_out_family: str,
    seed: int = PRIMARY_SEED,
) -> list[TrafficBatch]:
    """Build calibration batches, allowing row reuse across prevalences."""

    batches = []

    for prevalence in ATTACK_PREVALENCE_LEVELS:

        batches.extend(
            make_calibration_batches(
                validation=validation,
                held_out_family=held_out_family,
                prevalence=prevalence,
                seed=seed,
            )
        )

    return batches


def make_baseline_batches(
    validation: pd.DataFrame,
    held_out_family: str,
    seed: int = PRIMARY_SEED,
) -> list[TrafficBatch]:
    """Sample reference batches at the fixed baseline prevalence."""

    return make_calibration_batches(
        validation=validation,
        held_out_family=held_out_family,
        prevalence=BASELINE_PREVALENCE,
        seed=seed,
    )
