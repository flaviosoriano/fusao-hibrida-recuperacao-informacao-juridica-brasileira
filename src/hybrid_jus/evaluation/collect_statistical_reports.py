#!/usr/bin/env python3
"""Collect configured statistical comparison reports into one long CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid_jus.experiments.config import load_config


DEFAULT_CONFIG = Path("experiments/jua_paper_rrf_vs_baselines.yaml")
DEFAULT_REPORT = Path("outputs/results/comparisons/rrf_qwen3_4b_simple_vs_all_baselines.csv")

FIELDNAMES = [
    "comparison",
    "baseline",
    "treatment",
    "dataset",
    "metric",
    "queries",
    "baseline_mean",
    "treatment_mean",
    "delta",
    "relative_delta_pct",
    "p_value",
    "p_value_holm",
    "significant",
    "significant_holm",
    "alpha",
    "treatment_wins",
    "baseline_wins",
    "ties",
    "test",
    "iterations",
]


def read_report(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Statistical report does not exist: {path}")
    delimiter = "\t" if path.suffix == ".tsv" else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def collect_rows(config_path: Path) -> list[dict[str, str]]:
    config = load_config(config_path)
    rows = []
    for comparison in config.comparisons:
        for row in read_report(comparison.report):
            rows.append(
                {
                    "comparison": comparison.comparison_id,
                    "baseline": comparison.baseline,
                    "treatment": comparison.treatment,
                    **{field: row.get(field, "") for field in FIELDNAMES if field not in {"comparison", "baseline", "treatment"}},
                }
            )
    return rows


def write_report(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    delimiter = "\t" if path.suffix == ".tsv" else ","
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        rows = collect_rows(args.config)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    write_report(rows, args.report)
    print(json.dumps({"report": str(args.report), "rows": len(rows)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
