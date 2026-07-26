#!/usr/bin/env python3
"""Generate figures from the RRF-vs-rerank statistical test report."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


matplotlib_config_dir = Path("/tmp/hybrid_jus_matplotlib")
matplotlib_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config_dir))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


DEFAULT_INPUT = Path("outputs/results/comparisons/rrf_vs_rerank/statistical_tests.csv")
DEFAULT_OUTPUT_DIR = Path("outputs/results/comparisons/rrf_vs_rerank/figures")
DEFAULT_METRIC = "NDCG@10"
DEFAULT_AGGREGATE = "overall_micro"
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
COMPARISON_LABELS = {
    "rrf_qwen3_4b_vs_rerank_qwen3_4b": "Qwen3 4B",
    "rrf_qwen3_8b_vs_rerank_qwen3_8b": "Qwen3 8B",
    "rrf_qwen3_4b_ft_vs_rerank_qwen3_4b_ft": "Qwen3 4B FT",
    "rrf_qwen3_0_6b_ft_vs_rerank_qwen3_0_6b_ft": "Qwen3 0.6B FT",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict[str, str], field: str) -> float:
    return float(row[field])


def as_bool(row: dict[str, str], field: str) -> bool:
    return str(row.get(field, "")).lower() == "true"


def metric_slug(metric: str) -> str:
    return metric.lower().replace("@", "_").replace("/", "_")


def comparison_label(comparison: str) -> str:
    return COMPARISON_LABELS.get(comparison, comparison)


def dataset_sort_key(dataset: str) -> tuple[int, str]:
    if dataset in DATASET_ORDER:
        return DATASET_ORDER.index(dataset), dataset
    return len(DATASET_ORDER), dataset


def comparison_order(rows: list[dict[str, str]]) -> list[str]:
    seen = []
    for row in rows:
        comparison = row["comparison"]
        if comparison not in seen:
            seen.append(comparison)
    return seen


def format_delta(value: float) -> str:
    return f"{value:+.3f}"


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_overall_deltas(rows: list[dict[str, str]], metric: str, output_dir: Path, fmt: str, dpi: int) -> Path:
    filtered = [
        row
        for row in rows
        if row["metric"] == metric and row["dataset"] in {"overall_micro", "overall_macro", "overall_macro_stratified"}
    ]
    comparisons = comparison_order(filtered)
    aggregate_order = ["overall_micro", "overall_macro", "overall_macro_stratified"]
    aggregates = [aggregate for aggregate in aggregate_order if any(row["dataset"] == aggregate for row in filtered)]
    by_key = {(row["comparison"], row["dataset"]): row for row in filtered}

    x = np.arange(len(comparisons))
    width = 0.25 if len(aggregates) >= 3 else 0.36
    fig, ax = plt.subplots(figsize=(11, 5.8))
    colors = {"overall_micro": "#2f6f73", "overall_macro": "#b85c38", "overall_macro_stratified": "#4f5d8c"}

    for index, aggregate in enumerate(aggregates):
        offsets = x + (index - (len(aggregates) - 1) / 2.0) * width
        values = []
        lower_errors = []
        upper_errors = []
        markers = []
        for comparison in comparisons:
            row = by_key[(comparison, aggregate)]
            value = as_float(row, "delta_mean")
            values.append(value)
            lower_errors.append(value - as_float(row, "ci95_low"))
            upper_errors.append(as_float(row, "ci95_high") - value)
            markers.append(as_bool(row, "significant_adjusted"))

        ax.bar(offsets, values, width=width, label=aggregate, color=colors[aggregate], alpha=0.88)
        ax.errorbar(offsets, values, yerr=[lower_errors, upper_errors], fmt="none", ecolor="#202020", capsize=4, linewidth=1.1)
        for offset, value, significant in zip(offsets, values, markers, strict=True):
            if significant:
                va = "bottom" if value >= 0 else "top"
                text_y = value + (0.004 if value >= 0 else -0.004)
                ax.text(offset, text_y, "*", ha="center", va=va, fontsize=14, fontweight="bold")

    ax.axhline(0.0, color="#202020", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([comparison_label(comparison) for comparison in comparisons], rotation=0)
    ax.set_ylabel(f"Delta medio {metric} (RRF - rerank)")
    ax.set_title(f"RRF vs rerank: delta agregado em {metric}")
    ax.legend(frameon=False, ncols=2)
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.8, alpha=0.7)
    fig.tight_layout()
    return save_figure(fig, output_dir / f"overall_{metric_slug(metric)}_deltas.{fmt}", dpi=dpi)


def plot_delta_heatmap(rows: list[dict[str, str]], metric: str, output_dir: Path, fmt: str, dpi: int) -> Path:
    filtered = [row for row in rows if row["metric"] == metric]
    datasets = sorted({row["dataset"] for row in filtered}, key=dataset_sort_key)
    comparisons = comparison_order(filtered)
    by_key = {(row["dataset"], row["comparison"]): row for row in filtered}

    matrix = np.array(
        [
            [as_float(by_key[(dataset, comparison)], "delta_mean") for comparison in comparisons]
            for dataset in datasets
        ]
    )
    max_abs = max(abs(float(matrix.min())), abs(float(matrix.max())), 0.001)

    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    image = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs), aspect="auto")
    ax.set_xticks(np.arange(len(comparisons)))
    ax.set_xticklabels([comparison_label(comparison) for comparison in comparisons], rotation=30, ha="right")
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels(datasets)
    ax.set_title(f"Delta medio por dataset em {metric}")

    for row_index, dataset in enumerate(datasets):
        for col_index, comparison in enumerate(comparisons):
            row = by_key[(dataset, comparison)]
            label = format_delta(as_float(row, "delta_mean"))
            if as_bool(row, "significant_adjusted"):
                label += "*"
            ax.text(col_index, row_index, label, ha="center", va="center", fontsize=8.5, color="#111111")

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Delta medio (RRF - rerank)")
    fig.tight_layout()
    return save_figure(fig, output_dir / f"{metric_slug(metric)}_delta_heatmap.{fmt}", dpi=dpi)


def plot_wins_losses_ties(
    rows: list[dict[str, str]],
    metric: str,
    aggregate: str,
    output_dir: Path,
    fmt: str,
    dpi: int,
) -> Path:
    filtered = [row for row in rows if row["metric"] == metric and row["dataset"] == aggregate]
    comparisons = comparison_order(filtered)
    by_comparison = {row["comparison"]: row for row in filtered}

    wins = np.array([int(by_comparison[comparison]["wins"]) for comparison in comparisons])
    losses = np.array([int(by_comparison[comparison]["losses"]) for comparison in comparisons])
    ties = np.array([int(by_comparison[comparison]["ties"]) for comparison in comparisons])
    totals = wins + losses + ties
    win_pct = wins / totals * 100.0
    loss_pct = losses / totals * 100.0
    tie_pct = ties / totals * 100.0

    y = np.arange(len(comparisons))
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.barh(y, win_pct, color="#2f6f73", label="wins")
    ax.barh(y, loss_pct, left=win_pct, color="#b85c38", label="losses")
    ax.barh(y, tie_pct, left=win_pct + loss_pct, color="#b9b9b9", label="ties")

    for idx, total in enumerate(totals):
        ax.text(101.0, idx, f"n={int(total)}", va="center", fontsize=9)

    ax.set_xlim(0, 112)
    ax.set_yticks(y)
    ax.set_yticklabels([comparison_label(comparison) for comparison in comparisons])
    ax.set_xlabel("Percentual de queries")
    ax.set_title(f"Wins/losses/ties por query em {aggregate} ({metric})")
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="x", color="#d8d8d8", linewidth=0.8, alpha=0.7)
    fig.tight_layout()
    return save_figure(fig, output_dir / f"{aggregate}_{metric_slug(metric)}_wins_losses_ties.{fmt}", dpi=dpi)


def render_visualizations(input_path: Path, output_dir: Path, metric: str, aggregate: str, fmt: str, dpi: int) -> list[Path]:
    rows = read_rows(input_path)
    outputs = [
        plot_overall_deltas(rows, metric=metric, output_dir=output_dir, fmt=fmt, dpi=dpi),
        plot_delta_heatmap(rows, metric=metric, output_dir=output_dir, fmt=fmt, dpi=dpi),
        plot_wins_losses_ties(rows, metric=metric, aggregate=aggregate, output_dir=output_dir, fmt=fmt, dpi=dpi),
    ]
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    parser.add_argument("--aggregate", default=DEFAULT_AGGREGATE)
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = render_visualizations(
        input_path=args.input,
        output_dir=args.output_dir,
        metric=args.metric,
        aggregate=args.aggregate,
        fmt=args.format,
        dpi=args.dpi,
    )
    print(json.dumps([str(path) for path in outputs], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
