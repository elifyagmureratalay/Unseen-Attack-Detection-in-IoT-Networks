import pandas as pd

from config import (
    PROCESSED_DATA_DIR,
    METADATA_COLUMNS,
    ATTACK_FAMILIES,
)


def get_feature_columns(df):

    return [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]


def feature_hashes(df, features):

    return pd.util.hash_pandas_object(
        df[features].astype("float64"),
        index=False,
    )


def remove_overlap(reference, target, features):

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


def load_experiment_data(held_out_family=None):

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