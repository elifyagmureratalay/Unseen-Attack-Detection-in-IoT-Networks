"""Exercise strict and partial checks with synthetic artifacts."""

from pathlib import Path

import pandas as pd
import pytest

from src import final_reliability_validation as reliability
from src import final_validation as phase1


def test_partial_validation_rejects_empty_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(phase1, "ROOT_DIR", tmp_path)
    files = phase1._model_files()
    with pytest.raises(AssertionError, match="standard_detection.py"):
        phase1.check_models()
    assert phase1._check_local_files(files, skip_gitignored=True) == 12
    model = next(iter(files))
    model.parent.mkdir(parents=True)
    model.touch()
    with pytest.raises(AssertionError, match="Empty file"):
        phase1._check_local_files(files, skip_gitignored=True)


def test_missing_batch_tables_list_both_producers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reliability, "METRICS", tmp_path)
    with pytest.raises(AssertionError) as error:
        reliability._check_local_tables(skip_gitignored=False)
    assert "experiments/monitoring_comparison.py" in str(error.value)
    assert "experiments/reliability_quadrant_analysis.py" in str(error.value)
    assert reliability._check_local_tables(skip_gitignored=True) == 2


def test_partial_validation_still_checks_existing_batch_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reliability, "METRICS", tmp_path)
    filename = "reliability_quadrant_batches.csv"
    monkeypatch.setitem(reliability.LOCAL_TABLES, filename, ("producer.py", 1))
    table = tmp_path / filename
    table.write_text("degraded,warning,quadrant\n1,0,Q3\n", encoding="utf-8")
    assert reliability._check_local_tables(skip_gitignored=True) == 1
    table.write_text("degraded,warning,quadrant\n1,0,Q4\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=filename):
        reliability._check_local_tables(skip_gitignored=True)


def test_clean_seed_run_needs_no_diagnostics_but_changes_require_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reliability, "METRICS", tmp_path)
    keys = dict.fromkeys(reliability.MONITOR_KEYS, "test")
    rates = dict.fromkeys(reliability.WARNING_METRICS, 0.5)
    summary = pd.DataFrame([{**keys, **rates, "spearman_correlation": 0.1}])
    seeds = summary.assign(seed=42)
    batches = pd.DataFrame([{
        **keys, "batch_id": 1, "seed": 42, "tp": 1, "tn": 499,
        "fp": 0, "fn": 0, "ba_degraded": 0, "fpr_degraded": 0,
    }])
    reliability._validate_reproducibility(summary, seeds, batches, batches)
    (tmp_path / "reproducibility_diagnostics").mkdir()
    reliability._validate_reproducibility(summary, seeds, batches, batches)
    seeds["spearman_correlation"] = 0.2
    with pytest.raises(AssertionError, match="numerical_discrepancies.csv"):
        reliability._validate_reproducibility(summary, seeds, batches, batches)
