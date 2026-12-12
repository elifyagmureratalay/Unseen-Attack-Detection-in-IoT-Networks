"""Refresh the marked repository tree in the local structure document."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
START = "<!-- PROJECT_STRUCTURE:START -->"
END = "<!-- PROJECT_STRUCTURE:END -->"
EXCLUDE = {
    ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
    ".mypy_cache", ".ruff_cache", ".DS_Store", ".coverage",
}
PLACEHOLDERS = {
    ".idea": "Local IDE metadata",
    ".logs": "Daily development logs",
    ".venv": "Project Python environment",
    "data/raw": "CICIoT2023 CSV files",
    "data/processed": "Prepared Parquet splits",
    "models": "Fitted IDS models",
    "results/figures": "Phase 1 figures",
    "results/metrics": "Phase 1 tables",
    "results/reliability/calibration": "Frozen calibration artifacts",
    "results/reliability/figures": "Extended figures",
    "results/reliability/metrics": "Extended tables and diagnostics",
}


def tree(root: Path) -> str:
    """List stable project paths without descending into local data or caches."""
    lines = [root.name + "/"]

    def visit(directory: Path, prefix: str) -> None:
        entries = [
            p for p in directory.iterdir()
            if p.name not in EXCLUDE and not p.name.startswith(".env")
            and p.suffix != ".pyc"
        ]
        entries.sort(key=lambda p: (not p.is_dir(), p.name.casefold(), p.name))
        for index, path in enumerate(entries):
            last = index == len(entries) - 1
            label = prefix + ("`-- " if last else "|-- ") + path.name
            key = path.relative_to(root).as_posix()
            if path.is_dir():
                label += "/"
            if key in PLACEHOLDERS:
                label += "  # " + PLACEHOLDERS[key]
            lines.append(label)
            if (path.is_dir() and key not in PLACEHOLDERS
                    and not path.is_symlink() and not path.is_junction()):
                visit(path, prefix + ("    " if last else "|   "))

    visit(root, "")
    for key in ("data/raw", "data/processed", "models"):
        if not (root / key).is_dir():
            lines.append(f"# Absent locally: {key}/ ({PLACEHOLDERS[key]})")
    return "\n".join(lines)


def refresh(root: Path, *, check: bool) -> bool:
    """Return whether the tree was current and preserve surrounding bytes."""
    document = root / ".docs" / "PROJECT_STRUCTURE.md"
    original = document.read_bytes().decode("utf-8")
    if original.count(START) != 1 or original.count(END) != 1:
        raise ValueError("Expected one pair of PROJECT_STRUCTURE markers.")
    before, _, tail = original.partition(START)
    _, marker, after = tail.partition(END)
    if not marker:
        raise ValueError("The structure markers are out of order.")
    newline = "\r\n" if "\r\n" in original else "\n"
    block = f"{START}\n```text\n{tree(root)}\n```\n{END}"
    updated = before + block.replace("\n", newline) + after
    if original == updated:
        return True
    if not check:
        document.write_bytes(updated.encode("utf-8"))
    return False


def main() -> None:
    """Update the tree, or fail without writing when --check finds drift."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check without writing.")
    args = parser.parse_args()
    try:
        current = refresh(ROOT, check=args.check)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not current and args.check:
        parser.exit(1, "Tree is stale. Run python scripts/update_project_structure.py\n")
    print("Project structure is current." if current else "Updated project structure.")


if __name__ == "__main__":
    main()
