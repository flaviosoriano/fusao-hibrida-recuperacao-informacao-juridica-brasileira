#!/usr/bin/env python3
"""Render paper-style metric tables for all configured runs."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG = Path("experiments/jua_paper_rrf_vs_baselines.yaml")
DEFAULT_OUTPUT_DIR = Path("outputs/results/tables")
DEFAULT_METRICS = ("NDCG@10", "MRR@10", "MAP@10", "Recall@10")
DEFAULT_DATASET_ORDER = ("br_taxqa", "jua", "juris_tcu", "normas_tcu", "ulysses_rf", "overall")

RUN_LABELS = {
    "bm25": "BM25",
    "dense_qwen3_4b": "Dense Qwen3 4B",
    "dense_qwen3_8b": "Dense Qwen3 8B",
    "dense_qwen3_4b_ft": "Dense Qwen3 4B FT",
    "dense_qwen3_0_6b_ft": "Dense Qwen3 0.6B FT",
    "rerank_qwen3_4b": "BM25->Rerank Qwen3 4B",
    "rerank_qwen3_8b": "BM25->Rerank Qwen3 8B",
    "rerank_qwen3_4b_ft": "BM25->Rerank Qwen3 4B FT",
    "rerank_qwen3_0_6b_ft": "BM25->Rerank Qwen3 0.6B FT",
    "rrf_qwen3_4b_simple": "BM25+Dense Qwen3 4B RRF",
    "rrf_qwen3_8b_simple": "BM25+Dense Qwen3 8B RRF",
    "rrf_qwen3_4b_ft_simple": "BM25+Dense Qwen3 4B FT RRF",
    "rrf_qwen3_0_6b_ft_simple": "BM25+Dense Qwen3 0.6B FT RRF",
}


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    label: str
    kind: str
    report: Path


def read_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    return loaded


def configured_runs(config_path: Path) -> list[RunConfig]:
    config = read_config(config_path)
    runs = config.get("runs", [])
    if not isinstance(runs, list):
        raise ValueError(f"`runs` must be a list in {config_path}")

    output = []
    for item in runs:
        if not isinstance(item, dict):
            raise ValueError(f"Each run must be a mapping in {config_path}")
        run_id = str(item["id"])
        output.append(
            RunConfig(
                run_id=run_id,
                label=RUN_LABELS.get(run_id, run_id),
                kind=str(item.get("kind", "")),
                report=Path(str(item["report"])),
            )
        )
    return output


def read_metric_rows(run: RunConfig, metrics: tuple[str, ...]) -> list[dict[str, str]]:
    if not run.report.exists():
        raise FileNotFoundError(f"Missing metrics report for {run.run_id}: {run.report}")

    with run.report.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [metric for metric in metrics if metric not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing metric columns in {run.report}: {', '.join(missing)}")

        rows = []
        for row in reader:
            rows.append(
                {
                    "dataset": row["dataset"],
                    "run_id": run.run_id,
                    "model": run.label,
                    "kind": run.kind,
                    "queries": row.get("queries", ""),
                    **{metric: format_float(float(row[metric])) for metric in metrics},
                }
            )
        return rows


def format_float(value: float) -> str:
    return f"{value:.4f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def best_values(rows: list[dict[str, str]], metrics: tuple[str, ...]) -> dict[str, str]:
    best = {}
    for metric in metrics:
        values = [float(row[metric]) for row in rows if row.get(metric)]
        if values:
            best[metric] = format_float(max(values))
    return best


def maybe_bold(value: str, best: str | None, highlight_best: bool) -> str:
    if highlight_best and best is not None and value == best:
        return f"**{value}**"
    return value


def dataset_sort_key(dataset: str, dataset_order: tuple[str, ...]) -> tuple[int, str]:
    if dataset in dataset_order:
        return dataset_order.index(dataset), dataset
    return len(dataset_order), dataset


def render_dataset_section(
    dataset: str,
    rows: list[dict[str, str]],
    metrics: tuple[str, ...],
    highlight_best: bool,
) -> str:
    best = best_values(rows, metrics)
    body = []
    for row in rows:
        body.append(
            [
                row["model"],
                row["kind"],
                row["queries"],
                *[maybe_bold(row[metric], best.get(metric), highlight_best) for metric in metrics],
            ]
        )
    return f"## {dataset}\n\n" + markdown_table(["Model", "Kind", "Queries", *metrics], body)


def render_markdown(
    rows: list[dict[str, str]],
    metrics: tuple[str, ...],
    dataset_order: tuple[str, ...],
    highlight_best: bool,
    title: str,
) -> str:
    datasets = sorted({row["dataset"] for row in rows}, key=lambda value: dataset_sort_key(value, dataset_order))
    sections = [
        f"# {title}\n",
        "Valores sao metricas absolutas dos `metrics.csv` configurados. O melhor valor de cada metrica por dataset aparece em negrito.\n",
    ]
    for dataset in datasets:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        sections.append(render_dataset_section(dataset, dataset_rows, metrics, highlight_best))
    return "\n".join(sections)


def write_csv(path: Path, rows: list[dict[str, str]], metrics: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "run_id", "model", "kind", "queries", *metrics]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def render_tables(
    config_path: Path,
    output_dir: Path,
    metrics: tuple[str, ...],
    dataset_order: tuple[str, ...],
    highlight_best: bool = True,
) -> list[Path]:
    runs = configured_runs(config_path)
    rows = [row for run in runs for row in read_metric_rows(run, metrics)]
    rows.sort(key=lambda row: (dataset_sort_key(row["dataset"], dataset_order), [run.run_id for run in runs].index(row["run_id"])))

    overall_rows = [row for row in rows if row["dataset"] == "overall"]
    output_paths = [
        output_dir / "model_metrics_by_dataset.md",
        output_dir / "model_metrics_by_dataset.csv",
        output_dir / "model_metrics_overall.md",
        output_dir / "model_metrics_overall.csv",
    ]

    write_text(
        output_paths[0],
        render_markdown(rows, metrics, dataset_order, highlight_best, "Metricas por modelo e dataset"),
    )
    write_csv(output_paths[1], rows, metrics)
    write_text(
        output_paths[2],
        render_markdown(overall_rows, metrics, ("overall",), highlight_best, "Metricas overall por modelo"),
    )
    write_csv(output_paths[3], overall_rows, metrics)
    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASET_ORDER))
    parser.add_argument("--no-highlight-best", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = render_tables(
        config_path=args.config,
        output_dir=args.output_dir,
        metrics=tuple(args.metrics),
        dataset_order=tuple(args.datasets),
        highlight_best=not args.no_highlight_best,
    )
    print(json.dumps([str(path) for path in outputs], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
