"""Validation helpers for experiment run artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv

from hybrid_jus.experiments.config import RunSpec, expected_run_files


@dataclass(frozen=True)
class ValidationIssue:
    run_id: str
    path: Path
    message: str


def validate_run(run: RunSpec, datasets: tuple[str, ...]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for path in expected_run_files(run, datasets):
        if not path.exists():
            issues.append(ValidationIssue(run.run_id, path, "missing run.tsv"))
            continue
        try:
            has_rows = run_file_has_required_shape(path)
        except (OSError, ValueError) as exc:
            issues.append(ValidationIssue(run.run_id, path, str(exc)))
            continue
        if not has_rows:
            issues.append(ValidationIssue(run.run_id, path, "run.tsv has no query rows"))
    return issues


def run_file_has_required_shape(path: Path) -> bool:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "corpus-id", "rank", "score", "run-name"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing run columns: {sorted(missing)}")
        return next(reader, None) is not None
