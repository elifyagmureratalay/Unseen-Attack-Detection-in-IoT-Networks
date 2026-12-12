"""Check traffic composition and source identities on synthetic records."""

import pandas as pd
import pytest

from src.batch_generator import make_traffic_batches, summarize_batches


@pytest.fixture
def traffic() -> pd.DataFrame:
    """Use overlapping row numbers across three distinct source files."""
    families = ["Benign"] * 8 + ["Mirai"] * 8 + ["Web"] * 8
    return pd.DataFrame({
        "label": [0] * 8 + [1] * 16,
        "attack_family": families,
        "source_file": families,
        "source_row": list(range(8)) * 3,
    })


@pytest.mark.parametrize(
    ("condition", "known", "unseen"),
    [("known", 3, 0), ("unseen", 0, 3), ("mixed", 1, 2)],
)
def test_batches_repeat_for_a_seed_without_reusing_source_rows(
    traffic: pd.DataFrame,
    condition: str,
    known: int,
    unseen: int,
) -> None:
    options = dict(condition=condition, batch_size=6, n_batches=2, seed=7)
    batches = make_traffic_batches(traffic, "Web", 0.5, **options)
    repeated = make_traffic_batches(traffic, "Web", 0.5, **options)
    rows = pd.concat([item["data"] for item in batches])
    assert len(rows) == 12
    assert not rows.duplicated(["source_file", "source_row"]).any()
    for first, second in zip(batches, repeated, strict=True):
        pd.testing.assert_frame_equal(first["data"], second["data"])
        families = first["data"]["attack_family"]
        assert (families == "Mirai").sum() == known
        assert (families == "Web").sum() == unseen
        assert (families == "Benign").sum() == 3


def test_zero_prevalence_has_its_own_condition(traffic: pd.DataFrame) -> None:
    batches = make_traffic_batches(
        traffic, "Web", 0, batch_size=4, n_batches=2
    )
    summary = summarize_batches(batches)
    assert "data" not in summary
    assert summary["condition"].eq("benign_only").all()
    assert summary["actual_prevalence"].eq(0).all()
    assert summary["batch_id"].is_unique


def test_small_pool_fails_without_replacement(traffic: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Insufficient unseen samples"):
        make_traffic_batches(traffic, "Web", 1.0, batch_size=5, n_batches=2)
