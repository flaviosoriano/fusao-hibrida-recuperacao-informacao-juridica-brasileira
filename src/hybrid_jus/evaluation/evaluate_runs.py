#!/usr/bin/env python3
"""Evaluate IR run files against prepared qrels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ir_measures
from ir_measures import AP, P, Qrel as IrQrel, R, RR, ScoredDoc, nDCG

from hybrid_jus.retrieval.bm25.io import read_qrels, read_run


DEFAULT_PREPARED_DIR = Path("artifacts/data/prepared")
DEFAULT_DATASET = "all"
DEFAULT_QRELS = None
DEFAULT_BM25_RUNS_DIR = Path("outputs/runs/bm25")
DEFAULT_BM25_REPORT = Path("outputs/results/bm25/metrics.csv")

CUTOFFS = (1, 3, 5, 10, 20, 50, 100)
METRIC_FAMILIES = (
    ("P", P),
    ("Recall", R),
    ("NDCG", nDCG),
    ("MRR", RR),
    ("MAP", AP),
)
METRIC_MEASURES = {
    f"{label}@{cutoff}": measure @ cutoff
    for label, measure in METRIC_FAMILIES
    for cutoff in CUTOFFS
}
METRICS = tuple(METRIC_MEASURES)
OVERALL_DATASET = "overall"


def default_qrels(dataset_dir: Path) -> Path:
    candidates = [dataset_dir / "qrels_test.tsv", dataset_dir / "qrels_validation.tsv", dataset_dir / "qrels_train.tsv"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{dataset_dir}: no qrels_test.tsv, qrels_validation.tsv, or qrels_train.tsv found")


def dataset_dirs(prepared_dir: Path, dataset: str) -> list[Path]:
    if dataset == "all":
        return sorted(path for path in prepared_dir.iterdir() if path.is_dir())
    return [prepared_dir / dataset]


def ir_qrels(qrels_path: Path) -> list[IrQrel]:
    qrels = []
    for qrel in read_qrels(qrels_path):
        if not qrel.score.is_integer():
            raise ValueError(f"{qrels_path}: qrel score must be an integer relevance grade: {qrel.score}")
        qrels.append(IrQrel(qrel.query_id, qrel.doc_id, int(qrel.score)))
    return qrels


def ir_run(run_path: Path) -> list[ScoredDoc]:
    return [
        ScoredDoc(query_id, doc_id, score)
        for query_id, ranking in read_run(run_path).items()
        for doc_id, _rank, score in ranking
    ]


def evaluate_run(qrels_path: Path, run_path: Path) -> dict[str, float | int | str]:
    qrels = ir_qrels(qrels_path)
    run = ir_run(run_path)
    aggregate = ir_measures.calc_aggregate(list(METRIC_MEASURES.values()), qrels, run)
    query_count = len({qrel.query_id for qrel in qrels})

    return {
        "qrels": str(qrels_path),
        "run": str(run_path),
        "queries": query_count,
        **{label: aggregate[measure] for label, measure in METRIC_MEASURES.items()},
    }


def evaluate_datasets(
    prepared_dir: Path,
    runs_dir: Path,
    dataset: str,
    qrels_path: Path | None = None,
    include_overall: bool = True,
) -> list[dict[str, float | int | str]]:
    if qrels_path is not None and dataset == "all":
        raise ValueError("--qrels can only be used with a single dataset.")

    rows = []
    for dataset_dir in dataset_dirs(prepared_dir, dataset):
        selected_qrels = qrels_path if qrels_path is not None else default_qrels(dataset_dir)
        run_path = runs_dir / dataset_dir.name / "run.tsv"
        if not run_path.exists():
            raise FileNotFoundError(f"Run file does not exist: {run_path}")
        rows.append({"dataset": dataset_dir.name, **evaluate_run(qrels_path=selected_qrels, run_path=run_path)})
    if include_overall and len(rows) > 1:
        rows.append(overall_row(rows))
    return rows


def overall_row(rows: list[dict[str, float | int | str]]) -> dict[str, float | int | str]:
    total_queries = sum(int(row["queries"]) for row in rows)
    metrics = {
        metric: (sum(float(row[metric]) for row in rows) / len(rows) if rows else 0.0)
        for metric in METRICS
    }
    return {
        "dataset": OVERALL_DATASET,
        "qrels": "multiple",
        "run": "multiple",
        "queries": total_queries,
        **metrics,
    }


def write_report(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return

    delimiter = "\t" if path.suffix == ".tsv" else ","
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "qrels", "run", "queries", *METRICS], delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(default_runs: Path, default_report: Path) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--runs", type=Path, default=default_runs)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset name, or 'all'.")
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS, help="Explicit qrels file for single-dataset evaluation.")
    parser.add_argument("--report", type=Path, default=default_report)
    return parser.parse_args()


def main(
    default_runs: Path = DEFAULT_BM25_RUNS_DIR,
    default_report: Path = DEFAULT_BM25_REPORT,
) -> None:
    args = parse_args(default_runs=default_runs, default_report=default_report)
    try:
        rows = evaluate_datasets(
            prepared_dir=args.prepared,
            runs_dir=args.runs,
            dataset=args.dataset,
            qrels_path=args.qrels,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    write_report(rows, args.report)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
