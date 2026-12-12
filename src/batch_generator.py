"""
Reproducible traffic batch generation for IDS reliability experiments.
"""

from collections.abc import Iterable
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd

from src.reliability_config import (
    BATCH_SIZE,
    BATCHES_PER_SCENARIO,
    PRIMARY_SEED,
)


class TrafficBatch(TypedDict):
    """Sampled traffic and its requested and realized composition."""

    batch_id: str
    held_out_family: str
    condition: str
    seed: int
    prevalence: float
    actual_prevalence: float
    batch_size: int
    benign_count: int
    known_attack_count: int
    unseen_attack_count: int
    data: pd.DataFrame
    calibration_family: NotRequired[str]


def make_traffic_batches(
    df: pd.DataFrame,
    held_out_family: str,
    prevalence: float,
    condition: str = "unseen",
    batch_size: int = BATCH_SIZE,
    n_batches: int = BATCHES_PER_SCENARIO,
    seed: int = PRIMARY_SEED,
) -> list[TrafficBatch]:
    """Sample without replacement within one scenario and seed.

    Other scenarios or seeds may reuse rows. Mixed batches assign an odd
    attack sample to the held-out family. Insufficient pools raise ValueError.
    """

    if not 0 <= prevalence <= 1:
        raise ValueError("Invalid attack prevalence.")

    if condition not in ["known", "unseen", "mixed"]:
        raise ValueError("Invalid traffic condition.")

    if batch_size <= 0 or n_batches <= 0:
        raise ValueError("Batch size and count must be positive.")

    rng = np.random.default_rng(seed)

    # --------------------------------------------------------
    # Identify traffic pools
    # --------------------------------------------------------

    benign = df[df["label"] == 0]

    known = df[
        (df["label"] == 1)
        & (df["attack_family"] != held_out_family)
    ]

    unseen = df[
        (df["label"] == 1)
        & (df["attack_family"] == held_out_family)
    ]

    # --------------------------------------------------------
    # Calculate batch composition
    # --------------------------------------------------------

    attack_count = int(round(batch_size * prevalence))
    benign_count = batch_size - attack_count

    if condition == "known":
        known_count = attack_count
        unseen_count = 0

    elif condition == "unseen":
        known_count = 0
        unseen_count = attack_count

    else:
        known_count = attack_count // 2
        unseen_count = attack_count - known_count

    # --------------------------------------------------------
    # Randomize each pool reproducibly
    # --------------------------------------------------------

    def shuffle_pool(pool: pd.DataFrame) -> pd.DataFrame:

        return pool.iloc[
            rng.permutation(len(pool))
        ].reset_index(drop=True)

    benign = shuffle_pool(benign)
    known = shuffle_pool(known)
    unseen = shuffle_pool(unseen)

    pools = {
        "benign": benign,
        "known": known,
        "unseen": unseen,
    }

    counts = {
        "benign": benign_count,
        "known": known_count,
        "unseen": unseen_count,
    }

    # --------------------------------------------------------
    # Validate available data capacity
    # --------------------------------------------------------

    for name, count in counts.items():

        required = count * n_batches
        available = len(pools[name])

        if required > available:
            raise ValueError(
                f"Insufficient {name} samples. "
                f"Required: {required}, "
                f"available: {available}."
            )

    # --------------------------------------------------------
    # Generate non-overlapping batches within the scenario
    # --------------------------------------------------------

    batches = []

    for i in range(n_batches):

        parts = []

        for name, count in counts.items():

            if count == 0:
                continue

            start = i * count
            end = start + count

            parts.append(
                pools[name].iloc[start:end]
            )

        batch = pd.concat(
            parts,
            ignore_index=True,
        )

        # Randomize order within the batch.

        batch = batch.iloc[
            rng.permutation(len(batch))
        ].reset_index(drop=True)

        effective_condition = (
            "benign_only"
            if attack_count == 0
            else condition
        )

        batch_id = (
            f"{held_out_family}_"
            f"{effective_condition}_"
            f"p{int(round(prevalence * 100)):03d}_"
            f"s{seed}_b{i:03d}"
        )

        batches.append({
            "batch_id": batch_id,
            "held_out_family": held_out_family,
            "condition": effective_condition,
            "seed": seed,
            "prevalence": prevalence,
            "actual_prevalence": attack_count / batch_size,
            "batch_size": batch_size,
            "benign_count": benign_count,
            "known_attack_count": known_count,
            "unseen_attack_count": unseen_count,
            "data": batch,
        })

    validate_batches(batches)

    return batches


def validate_batches(batches: Iterable[TrafficBatch]) -> bool:
    """Assert batch composition and source-row uniqueness within a scenario."""

    seen_ids = set()

    for item in batches:

        batch = item["data"]
        family = item["held_out_family"]

        assert len(batch) == item["batch_size"]

        assert int((batch["label"] == 0).sum()) == (
            item["benign_count"]
        )

        known_count = int((
            (batch["label"] == 1)
            & (batch["attack_family"] != family)
        ).sum())

        unseen_count = int((
            (batch["label"] == 1)
            & (batch["attack_family"] == family)
        ).sum())

        assert known_count == item["known_attack_count"]

        assert unseen_count == item["unseen_attack_count"]

        assert np.isclose(
            batch["label"].mean(),
            item["actual_prevalence"],
        )

        row_ids = set(zip(
            batch["source_file"],
            batch["source_row"],
        ))

        assert len(row_ids) == len(batch)

        assert not seen_ids.intersection(row_ids), (
            "Repeated source rows within scenario."
        )

        seen_ids.update(row_ids)

    return True


def summarize_batches(batches: Iterable[TrafficBatch]) -> pd.DataFrame:
    """Collect one metadata row per batch without the sampled records."""

    return pd.DataFrame([
        {
            key: value
            for key, value in item.items()
            if key != "data"
        }
        for item in batches
    ])
