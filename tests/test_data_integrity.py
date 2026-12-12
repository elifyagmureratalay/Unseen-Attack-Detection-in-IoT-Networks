"""Check source identities, overlap removal and held-out family exclusion."""

from pathlib import Path

import pandas as pd
import pytest

from src import data_loader, prepare_dataset, reliability_data
from src.config import METADATA_COLUMNS


def test_clean_block_preserves_source_row(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = pd.DataFrame({"rate": [0, 2, 2, float("inf"), "invalid", 4, 9]})
    monkeypatch.setattr(pd, "read_csv", lambda path: raw)
    block, features = prepare_dataset.load_block({
        "source_file": "Web/sample.csv",
        "attack_type": "XSS",
        "attack_family": "Web",
        "start_row": 1,
        "end_row": 6,
    })
    assert block["source_row"].tolist() == [1, 5]
    assert features == data_loader.get_feature_columns(block) == ["rate"]
    assert block["label"].eq(1).all()


def test_held_out_family_and_overlap_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    def records(split: str, values: list[int], families: list[str]) -> pd.DataFrame:
        features = {f"feature_{i}": values for i in range(39)}
        return pd.DataFrame({
            **features,
            "source_file": split,
            "source_row": range(len(values)),
            "label": [int(f != "Benign") for f in families],
            "attack_family": families,
            "attack_type": families,
        })

    splits = {
        "train": records("train", [1, 2, 3], ["Benign", "Recon", "Web"]),
        "validation": records(
            "validation", [1, 3, *range(10, 20)], ["Benign", "Web"] + ["Recon"] * 10
        ),
        "test": records(
            "test", [1, 10, 3, 30, 31],
            ["Benign", "Web", "Web", "Benign", "Recon"],
        ),
    }

    def load(path: Path) -> pd.DataFrame:
        return splits[path.stem].copy()

    monkeypatch.setattr(pd, "read_parquet", load)
    primary = data_loader.load_experiment_data("Web")
    assert primary["test"]["feature_0"].tolist() == [3, 30]
    extended = reliability_data.load_reliability_data("Web")
    assert set(extended["features"]).isdisjoint(METADATA_COLUMNS)
    assert extended["test"]["feature_0"].tolist() == [3, 30, 31]
    roles = extended["validation_roles"]
    assert {key: len(value) for key, value in roles.items()} == {
        "ids_threshold": 4, "reliability_reference": 3, "monitor_calibration": 3,
    }
    assert sorted(pd.concat(roles.values())["feature_0"]) == list(range(10, 20))
    for frame in (extended["train"], *roles.values()):
        assert not frame["attack_family"].eq("Web").any()
