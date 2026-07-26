#!/usr/bin/env python3
"""Render readable Markdown tables from the consolidated RRF-vs-baselines statistics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_INPUT = Path("outputs/results/comparisons/rrf_vs_baselines/statistical_tests.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/results/comparisons/rrf_vs_baselines/tables")
DEFAULT_METRIC = "NDCG@10"
DATASET_ORDER = (
    "br_taxqa",
    "jua",
    "juris_tcu",
    "normas_tcu",
    "ulysses_rf",
    "overall_micro",
    "overall_macro",
    "overall_macro_stratified",
)
METRIC_ORDER = ("NDCG@10", "MRR@10", "MAP@10", "Recall@10")
COMPARISON_LABELS = {
    "bm25_vs_rrf_qwen3_4b_simple": "RRF 4B vs BM25",
    "dense_qwen3_4b_vs_rrf_qwen3_4b_simple": "RRF 4B vs Dense 4B",
    "rerank_qwen3_4b_vs_rrf_qwen3_4b_simple": "RRF 4B vs Rerank 4B",
    "bm25_vs_rrf_qwen3_8b_simple": "RRF 8B vs BM25",
    "dense_qwen3_8b_vs_rrf_qwen3_8b_simple": "RRF 8B vs Dense 8B",
    "rerank_qwen3_8b_vs_rrf_qwen3_8b_simple": "RRF 8B vs Rerank 8B",
    "bm25_vs_rrf_qwen3_4b_ft_simple": "RRF 4B FT vs BM25",
    "dense_qwen3_4b_ft_vs_rrf_qwen3_4b_ft_simple": "RRF 4B FT vs Dense 4B FT",
    "rerank_qwen3_4b_ft_vs_rrf_qwen3_4b_ft_simple": "RRF 4B FT vs Rerank 4B FT",
    "bm25_vs_rrf_qwen3_0_6b_ft_simple": "RRF 0.6B FT vs BM25",
    "dense_qwen3_0_6b_ft_vs_rrf_qwen3_0_6b_ft_simple": "RRF 0.6B FT vs Dense 0.6B FT",
    "rerank_qwen3_0_6b_ft_vs_rrf_qwen3_0_6b_ft_simple": "RRF 0.6B FT vs Rerank 0.6B FT",
    "best_non_rrf_vs_best_rrf": "Best RRF vs Best non-RRF",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dataset_sort_key(dataset: str) -> tuple[int, str]:
    if dataset in DATASET_ORDER:
        return DATASET_ORDER.index(dataset), dataset
    return len(DATASET_ORDER), dataset


def metric_sort_key(metric: str) -> tuple[int, str]:
    if metric in METRIC_ORDER:
        return METRIC_ORDER.index(metric), metric
    return len(METRIC_ORDER), metric


def comparison_label(comparison: str) -> str:
    return COMPARISON_LABELS.get(comparison, comparison)


def comparison_sort_key(comparison: str) -> tuple[int, str]:
    labels = list(COMPARISON_LABELS)
    if comparison in labels:
        return labels.index(comparison), comparison
    return len(labels), comparison


def as_float(row: dict[str, str], field: str) -> float:
    return float(row[field])


def significance_marker(row: dict[str, str]) -> str:
    if row.get("significant_adjusted") == "True":
        return "**"
    if row.get("significant_raw") == "True":
        return "*"
    return ""


def format_score(value: float) -> str:
    return f"{value:.4f}"


def format_delta(value: float, marker: str = "") -> str:
    return f"{value:+.4f}{marker}"


def format_ci(low: float, high: float) -> str:
    return f"[{low:+.4f}, {high:+.4f}]"


def format_p(value: float) -> str:
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def metric_slug(metric: str) -> str:
    return metric.lower().replace("@", "_").replace("/", "_")


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def render_overall_table(rows: list[dict[str, str]], dataset: str) -> str:
    filtered = sorted(
        [row for row in rows if row["dataset"] == dataset],
        key=lambda row: (comparison_sort_key(row["comparison"]), metric_sort_key(row["metric"])),
    )
    body = []
    for row in filtered:
        marker = significance_marker(row)
        body.append(
            [
                comparison_label(row["comparison"]),
                row["metric"],
                row["baseline_system"],
                format_score(as_float(row, "baseline_mean")),
                format_score(as_float(row, "treatment_mean")),
                format_delta(as_float(row, "delta_mean"), marker),
                format_ci(as_float(row, "ci95_low"), as_float(row, "ci95_high")),
                format_p(as_float(row, "p_value")),
                format_p(as_float(row, "p_value_adjusted")),
                f'{row["wins"]}/{row["losses"]}/{row["ties"]}',
            ]
        )

    title = f"# RRF vs baselines - {dataset}\n\n"
    legend = (
        "Delta positivo favorece o sistema RRF em `treatment_system`. "
        "IC 95% via bootstrap pareado. `**` indica significativo apos Holm; "
        "`*` indica apenas p-value raw significativo.\n\n"
    )
    return title + legend + markdown_table(
        ["Comparacao", "Metric", "Baseline", "Baseline mean", "RRF mean", "Delta", "IC 95%", "p raw", "p Holm", "W/L/T"],
        body,
    )


def render_metric_by_dataset(rows: list[dict[str, str]], metric: str) -> str:
    filtered = [row for row in rows if row["metric"] == metric]
    comparisons = sorted({row["comparison"] for row in filtered}, key=comparison_sort_key)
    by_key = {(row["comparison"], row["dataset"]): row for row in filtered}
    datasets = [dataset for dataset in DATASET_ORDER if any((comparison, dataset) in by_key for comparison in comparisons)]

    body = []
    for comparison in comparisons:
        line = [comparison_label(comparison)]
        for dataset in datasets:
            row = by_key.get((comparison, dataset))
            if row is None:
                line.append("")
                continue
            line.append(format_delta(as_float(row, "delta_mean"), significance_marker(row)))
        body.append(line)

    title = f"# Delta por dataset - {metric}\n\n"
    legend = "Cada celula e `RRF - baseline`. Delta positivo favorece RRF.\n\n"
    return title + legend + markdown_table(["Comparacao", *datasets], body)


def overall_wide_rows(rows: list[dict[str, str]], dataset: str) -> list[dict[str, str]]:
    filtered = [row for row in rows if row["dataset"] == dataset]
    comparisons = sorted({row["comparison"] for row in filtered}, key=comparison_sort_key)
    by_key = {(row["comparison"], row["metric"]): row for row in filtered}
    output = []
    for comparison in comparisons:
        wide = {"comparison": comparison_label(comparison)}
        sample = next(row for row in filtered if row["comparison"] == comparison)
        wide["baseline_system"] = sample["baseline_system"]
        wide["treatment_system"] = sample["treatment_system"]
        for metric in METRIC_ORDER:
            row = by_key.get((comparison, metric))
            if row is None:
                continue
            marker = significance_marker(row)
            wide[f"{metric}_baseline"] = format_score(as_float(row, "baseline_mean"))
            wide[f"{metric}_rrf"] = format_score(as_float(row, "treatment_mean"))
            wide[f"{metric}_delta"] = format_delta(as_float(row, "delta_mean"), marker)
            wide[f"{metric}_ci95"] = format_ci(as_float(row, "ci95_low"), as_float(row, "ci95_high"))
            wide[f"{metric}_p_holm"] = format_p(as_float(row, "p_value_adjusted"))
        output.append(wide)
    return output


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def render_tables(input_path: Path, output_dir: Path, metric: str) -> list[Path]:
    rows = sorted(
        read_rows(input_path),
        key=lambda row: (dataset_sort_key(row["dataset"]), metric_sort_key(row["metric"]), comparison_sort_key(row["comparison"])),
    )
    outputs = [
        output_dir / "overall_macro.md",
        output_dir / "overall_macro_stratified.md",
        output_dir / "overall_micro.md",
        output_dir / f"{metric_slug(metric)}_by_dataset.md",
        output_dir / "overall_macro_wide.csv",
        output_dir / "overall_macro_stratified_wide.csv",
        output_dir / "overall_micro_wide.csv",
    ]

    write_text(outputs[0], render_overall_table(rows, "overall_macro"))
    write_text(outputs[1], render_overall_table(rows, "overall_macro_stratified"))
    write_text(outputs[2], render_overall_table(rows, "overall_micro"))
    write_text(outputs[3], render_metric_by_dataset(rows, metric))
    write_csv(outputs[4], overall_wide_rows(rows, "overall_macro"))
    write_csv(outputs[5], overall_wide_rows(rows, "overall_macro_stratified"))
    write_csv(outputs[6], overall_wide_rows(rows, "overall_micro"))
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
