"""Exercise maintenance utilities against isolated project trees."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest

from scripts import devlog
from scripts import update_project_structure as structure


def test_log_retries_and_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(devlog, "ROOT", tmp_path)
    options = {"task_id": "review", "log_dir": tmp_path / ".logs"}
    start = argparse.Namespace(
        command="start", title="Review", objective="Check results", **options
    )
    note = argparse.Namespace(
        command="append", section="validation", text="Passed", event_id="one",
        **options,
    )
    with pytest.raises(ValueError, match="Start task"):
        devlog.record(note)

    day = datetime.now().astimezone().date()
    path = options["log_dir"] / f"{day}.md"
    history = f"# Development Log \u2014 {day}\r\n\r\nOlder work".encode()
    path.write_bytes(history)
    assert devlog.record(start) == path
    devlog.record(start)
    with ThreadPoolExecutor(max_workers=3) as writers:
        list(writers.map(devlog.record, [note] * 3))
    saved = path.read_bytes()
    assert saved.startswith(history)
    assert saved.count(b"(task-id: review)") == 1
    assert saved.count(b"Passed") == 1
    note.text = "Another check"
    with pytest.raises(ValueError, match="Conflicting event"):
        devlog.record(note)
    assert path.read_bytes() == saved
    note.event_id = None
    devlog.record(note)
    devlog.record(note)
    assert path.read_bytes().count(b"Another check") == 1


def test_structure_preserves_manual_text(tmp_path: Path) -> None:
    doc = tmp_path / ".docs" / "PROJECT_STRUCTURE.md"
    doc.parent.mkdir()
    before = b"Intro\r\n" + structure.START.encode()
    after = structure.END.encode() + b"\r\nKeep this text"
    original = before + b"\r\nold tree\r\n" + after
    doc.write_bytes(original)
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "ignored.csv").touch()
    assert not structure.refresh(tmp_path, check=True)
    assert doc.read_bytes() == original
    assert not structure.refresh(tmp_path, check=False)
    updated = doc.read_bytes()
    assert updated.startswith(before) and updated.endswith(after)
    assert b"raw/" in updated and b"ignored.csv" not in updated
    modified = doc.stat().st_mtime_ns
    assert structure.refresh(tmp_path, check=True)
    assert structure.refresh(tmp_path, check=False)
    assert doc.stat().st_mtime_ns == modified
    doc.write_text(structure.END + structure.START)
    with pytest.raises(ValueError, match="out of order"):
        structure.refresh(tmp_path, check=False)
