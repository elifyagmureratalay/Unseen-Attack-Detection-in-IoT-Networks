"""Append timestamped, retry-safe development notes to a local daily log."""

import argparse
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SECTIONS = {
    "objective": "Objective",
    "changes": "Changes Made",
    "decisions": "Decisions",
    "validation": "Tests and Validation",
    "issues": "Issues",
    "next-steps": "Next Steps",
    "status": "Status",
}


def identifier(value: str) -> str:
    """Keep task and event markers unambiguous in Markdown."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("Use letters, digits, dots, _ or -.")
    return value


@contextmanager
def writer_lock(directory: Path) -> Iterator[None]:
    """Wait briefly for another writer and only release our own lock."""
    lock = directory / ".devlog.lock"
    deadline = time.monotonic() + 5
    while True:
        try:
            lock.touch(exist_ok=False)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Inspect the existing log lock at {lock}")
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.unlink()


def record(args: argparse.Namespace) -> Path:
    """Append one event, rejecting conflicting retries or a missing start."""
    directory = args.log_dir.resolve()
    if directory == ROOT or not directory.is_relative_to(ROOT):
        raise ValueError("Choose a log directory inside the project.")
    directory.mkdir(parents=True, exist_ok=True)
    with writer_lock(directory):
        now = datetime.now().astimezone()
        day = now.date().isoformat()
        path = directory / f"{day}.md"
        history = path.read_text(encoding="utf-8-sig") if path.exists() else ""
        if history and not re.match(
            rf"^# Development Log [-\u2014] {day}\s*$", history, re.MULTILINE
        ):
            raise ValueError(f"Unexpected log header in {path}")

        task = args.task_id
        started = f"(task-id: {task})" in history
        timestamp = now.isoformat(timespec="seconds")
        if args.command == "start":
            if started:
                return path
            if "\n" in args.title or "\r" in args.title:
                raise ValueError("Use a single-line task title.")
            entry = (
                f"## {now:%H:%M} - {args.title} (task-id: {task})\n\n"
                f"{timestamp}\n\n### Objective\n{args.objective}\n"
            )
            for section in list(SECTIONS.values())[1:]:
                entry += f"\n### {section}\n"
            entry += "Partial\n"
        else:
            if not started:
                raise ValueError(f"Start task {task} for {day} first.")
            payload = f"{args.section}\n{args.text}"
            digest = sha256(payload.encode("utf-8")).hexdigest()
            event = args.event_id or digest
            prefix = f"<!-- task={task} event={event} "
            marker = f"{prefix}sha256={digest} -->"
            if marker in history:
                return path
            if prefix in history:
                raise ValueError(f"Conflicting event ID {event} for task {task}.")
            entry = (
                f"### {SECTIONS[args.section]} ({task})\n\n"
                f"{timestamp} - {args.text}\n\n{marker}\n"
            )
        header = f"# Development Log - {day}\n" if not history else ""
        separator = "\n" if not history or history.endswith("\n") else "\n\n"
        with path.open("ab") as log:
            log.write((header + separator + entry).encode("utf-8"))
    return path


def main() -> None:
    """Parse a task start or update and report the daily log path."""
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--task-id", required=True, type=identifier)
    common.add_argument("--log-dir", type=Path, default=ROOT / ".logs")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", parents=[common])
    start.add_argument("--title", required=True)
    start.add_argument("--objective", required=True)
    append = commands.add_parser("append", parents=[common])
    append.add_argument("--section", choices=SECTIONS, required=True)
    append.add_argument("--text", required=True)
    append.add_argument("--event-id", type=identifier)
    args = parser.parse_args()
    try:
        print(record(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
