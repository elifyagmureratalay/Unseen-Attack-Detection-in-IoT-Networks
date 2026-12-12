from typing import TypedDict

import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    METADATA_COLUMNS,
    ATTACK_FAMILIES,
)


class ExperimentData(TypedDict):
    """Filtered experiment splits, model inputs and overlap removal counts."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    features: list[str]
    overlap_audit: dict[str, int]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return model inputs in source order, excluding labels and provenance."""

    return [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]


def feature_hashes(df: pd.DataFrame, features: list[str]) -> pd.Series:
    """Hash float64 feature vectors independently of row IDs and labels."""

    return pd.util.hash_pandas_object(
        df[features].astype("float64"),
        index=False,
    )


def remove_overlap(
    reference: pd.DataFrame, target: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, int]:
    """Filter reference hash matches and return rows and removal count."""

    reference_hashes = set(
        feature_hashes(reference, features)
    )

    target_hashes = feature_hashes(
        target, features
    )

    keep_mask = ~target_hashes.isin(
        reference_hashes
    )

    removed = int((~keep_mask).sum())

    filtered = target.loc[
        keep_mask
    ].reset_index(drop=True)

    return filtered, removed


def load_experiment_data(held_out_family: str | None = None) -> ExperimentData:
    """Load splits and remove feature overlap with earlier splits.

    A held-out attack family is excluded from training and validation.
    Its test set contains only that family and benign traffic. Test rows
    are checked against both training and retained validation rows.
    """

    train = pd.read_parquet(
        PROCESSED_DATA_DIR / "train.parquet"
    )

    validation = pd.read_parquet(
        PROCESSED_DATA_DIR / "validation.parquet"
    )

    test = pd.read_parquet(
        PROCESSED_DATA_DIR / "test.parquet"
    )

    if held_out_family is not None:

        if (
            held_out_family not in ATTACK_FAMILIES
            or held_out_family == "Benign"
        ):
            raise ValueError(
                f"Invalid held-out family: "
                f"{held_out_family}"
            )

        train = train[
            train["attack_family"] != held_out_family
        ].copy()

        validation = validation[
            validation["attack_family"] != held_out_family
        ].copy()

        test = test[
            test["attack_family"].isin([
                "Benign",
                held_out_family,
            ])
        ].copy()

    features = get_feature_columns(train)

    validation, removed_val = remove_overlap(
        train,
        validation,
        features,
    )

    test, removed_test_train = remove_overlap(
        train,
        test,
        features,
    )

    test, removed_test_val = remove_overlap(
        validation,
        test,
        features,
    )

    audit = {
        "validation_removed": removed_val,
        "test_removed_train_overlap": removed_test_train,
        "test_removed_validation_overlap": removed_test_val,
    }

    if held_out_family is not None:

        assert held_out_family not in set(
            train["attack_family"]
        )

        assert held_out_family not in set(
            validation["attack_family"]
        )

        assert set(test["attack_family"]) == {
            "Benign",
            held_out_family,
        }

    return {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
        "features": features,
        "overlap_audit": audit,
    }
