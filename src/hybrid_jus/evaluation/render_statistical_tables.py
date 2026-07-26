#!/usr/bin/env python3
"""Render readable tables from the consolidated RRF-vs-baselines statistics."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path("outputs/results/comparisons/rrf_qwen3_4b_simple_vs_all_baselines.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/results/comparisons/tables")
DEFAULT_METRIC = "NDCG@10"
DATASET_ORDER = ("br_taxqa", "jua", "juris_tcu", "normas_tcu", "ulysses_rf", "overall_micro", "overall_macro")
METRIC_ORDER = ("NDCG@10", "MRR@10", "MAP@10", "Recall@10")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sort_key(row: dict[str, str]) -> tuple[int, int, str]:
    dataset = row["dataset"]
    metric = row["metric"]
    dataset_index = DATASET_ORDER.index(dataset) if dataset in DATASET_ORDER else len(DATASET_ORDER)
    metric_index = METRIC_ORDER.index(metric) if metric in METRIC_ORDER else len(METRIC_ORDER)
    return dataset_index, metric_index, row["baseline"]


def as_float(row: dict[str, str], field: str) -> float:
    return float(row[field])


def significance_marker(row: dict[str, str]) -> str:
    if row.get("significant_holm") == "True":
        return "**"
    if row.get("significant") == "True":
        return "*"
    return ""


def format_score(value: float) -> str:
    return f"{value:.4f}"


def format_delta(value: float, marker: str = "") -> str:
    return f"{value:+.4f}{marker}"


def format_pct(value: float) -> str:
    return f"{value:+.1f}%"


def format_p(value: float) -> str:
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def overall_rows(rows: list[dict[str, str]], dataset: str) -> list[dict[str, str]]:
    return sorted((row for row in rows if row["dataset"] == dataset), key=lambda row: (row["baseline"], row["metric"]))


def render_overall_table(rows: list[dict[str, str]], dataset: str) -> str:
    body = []
    for row in overall_rows(rows, dataset):
        marker = significance_marker(row)
        body.append(
            [
                row["baseline"],
                row["metric"],
                format_score(as_float(row, "baseline_mean")),
                format_score(as_float(row, "treatment_mean")),
                format_delta(as_float(row, "delta"), marker),
                format_pct(as_float(row, "relative_delta_pct")),
                format_p(as_float(row, "p_value_holm")),
                f'{row["treatment_wins"]}/{row["baseline_wins"]}/{row["ties"]}',
            ]
        )
    title = f"# RRF simples vs baselines - {dataset}\n\n"
    legend = "Delta positivo favorece `rrf_qwen3_4b_simple`. `**` indica significativo apos Holm; `*` indica apenas p-value raw significativo.\n\n"
    return title + legend + markdown_table(
        ["Baseline", "Metric", "Baseline", "RRF", "Delta", "Delta %", "p Holm", "W/L/T"],
        body,
    )


def render_metric_by_dataset(rows: list[dict[str, str]], metric: str) -> str:
    filtered = [row for row in rows if row["metric"] == metric and row["dataset"] in DATASET_ORDER]
    baselines = sorted({row["baseline"] for row in filtered})
    by_key = {(row["baseline"], row["dataset"]): row for row in filtered}
    datasets = [dataset for dataset in DATASET_ORDER if any((baseline, dataset) in by_key for baseline in baselines)]
    body = []
    for baseline in baselines:
        line = [baseline]
        for dataset in datasets:
            row = by_key.get((baseline, dataset))
            if row is None:
                line.append("")
                continue
            line.append(format_delta(as_float(row, "delta"), significance_marker(row)))
        body.append(line)
    title = f"# Delta por dataset - {metric}\n\n"
    legend = "Cada celula e `RRF - baseline`. Delta positivo favorece `rrf_qwen3_4b_simple`.\n\n"
    return title + legend + markdown_table(["Baseline", *datasets], body)


def overall_wide_rows(rows: list[dict[str, str]], dataset: str) -> list[dict[str, str]]:
    filtered = [row for row in rows if row["dataset"] == dataset]
    baselines = sorted({row["baseline"] for row in filtered})
    by_key = {(row["baseline"], row["metric"]): row for row in filtered}
    output = []
    for baseline in baselines:
        wide = {"baseline": baseline}
        for metric in METRIC_ORDER:
            row = by_key.get((baseline, metric))
            if row is None:
                continue
            marker = significance_marker(row)
            wide[f"{metric}_baseline"] = format_score(as_float(row, "baseline_mean"))
            wide[f"{metric}_rrf"] = format_score(as_float(row, "treatment_mean"))
            wide[f"{metric}_delta"] = format_delta(as_float(row, "delta"), marker)
            wide[f"{metric}_p_holm"] = format_p(as_float(row, "p_value_holm"))
        output.append(wide)
    return output


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def render_tables(input_path: Path, output_dir: Path, metric: str) -> list[Path]:
    rows = sorted(read_rows(input_path), key=sort_key)
    outputs = [
        output_dir / "overall_macro.md",
        output_dir / "overall_micro.md",
        output_dir / f"{metric.lower().replace('@', '_').replace('/', '_')}_by_dataset.md",
        output_dir / "overall_macro_wide.csv",
        output_dir / "overall_micro_wide.csv",
    ]

    write_text(outputs[0], render_overall_table(rows, "overall_macro"))
    write_text(outputs[1], render_overall_table(rows, "overall_micro"))
    write_text(outputs[2], render_metric_by_dataset(rows, metric))
    write_csv(outputs[3], overall_wide_rows(rows, "overall_macro"))
    write_csv(outputs[4], overall_wide_rows(rows, "overall_micro"))
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = render_tables(args.input, args.output_dir, args.metric)
    print(json.dumps([str(path) for path in outputs], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
