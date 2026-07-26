#!/usr/bin/env python3
"""Fuse BM25 and dense runs with simple or weighted RRF."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

from hybrid_jus.evaluation.evaluate_runs import default_qrels, evaluate_run
from hybrid_jus.fusion.rrf.fusion import fuse_runs, normalize_weights, rrf_run_name, write_fused_run


DEFAULT_PREPARED_DIR = Path("artifacts/data/prepared")
DEFAULT_BM25_RUNS = Path("outputs/runs/bm25")
DEFAULT_DENSE_RUNS = Path("outputs/runs/dense/qwen3-embedding-4b")
DEFAULT_OUTPUT = Path("outputs/runs/rrf")
DEFAULT_REPORT = Path("outputs/results/rrf/tuning.csv")
DEFAULT_DATASET = "all"
DEFAULT_K = 60
DEFAULT_TOP_K = 1000
DEFAULT_METRIC = "NDCG@10"
DEFAULT_K_GRID = "10,20,60,100"
DEFAULT_DENSE_WEIGHT_GRID = "0.2,0.3,0.4,0.5,0.6,0.7,0.8"


def dataset_dirs(prepared_dir: Path, dataset: str) -> list[Path]:
    if dataset == "all":
        return sorted(path for path in prepared_dir.iterdir() if path.is_dir())
    return [prepared_dir / dataset]


def parse_number_list(value: str, cast):
    items = []
    for raw in value.split(","):
        raw = raw.strip()
        if raw:
            items.append(cast(raw))
    if not items:
        raise ValueError("Grid values cannot be empty.")
    return items


def run_paths(dataset: str, bm25_runs: Path, dense_runs: Path) -> dict[str, Path]:
    paths = {
        "bm25": bm25_runs / dataset / "run.tsv",
        "dense": dense_runs / dataset / "run.tsv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing input run files: {missing}")
    return paths


def tuning_qrels(dataset_dir: Path) -> Path:
    candidates = [dataset_dir / "qrels_validation.tsv", dataset_dir / "qrels_train.tsv"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{dataset_dir}: tuning requires qrels_validation.tsv or qrels_train.tsv; "
        "refusing to tune on qrels_test.tsv"
    )


def write_tuning_report(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return

    fieldnames = ["dataset", "metric", "score", "k", "bm25_weight", "dense_weight", "run"]
    delimiter = "\t" if path.suffix == ".tsv" else ","
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def output_dir_for_mode(root: Path, mode: str, output_subdir: str | None = None) -> Path:
    output = root / mode
    if output_subdir:
        output = output / output_subdir
    return output


def fuse_dataset(
    dataset_dir: Path,
    bm25_runs: Path,
    dense_runs: Path,
    output_root: Path,
    mode: str,
    k: int,
    top_k: int,
    weights: dict[str, float],
    output_subdir: str | None = None,
) -> Path:
    paths = run_paths(dataset_dir.name, bm25_runs=bm25_runs, dense_runs=dense_runs)
    fused = fuse_runs(paths, k=k, weights=weights, top_k=top_k)
    run_name = rrf_run_name(mode=mode, k=k, weights=normalize_weights(list(paths), weights))
    output_path = output_dir_for_mode(output_root, mode, output_subdir) / dataset_dir.name / "run.tsv"
    write_fused_run(output_path, fused, run_name=run_name)
    return output_path


def tune_dataset(
    dataset_dir: Path,
    bm25_runs: Path,
    dense_runs: Path,
    output_root: Path,
    k_grid: list[int],
    dense_weight_grid: list[float],
    top_k: int,
    metric: str,
    output_subdir: str | None = None,
) -> dict[str, float | int | str]:
    qrels_path = tuning_qrels(dataset_dir)
    paths = run_paths(dataset_dir.name, bm25_runs=bm25_runs, dense_runs=dense_runs)

    best: dict[str, float | int | str] | None = None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "run.tsv"
        for k in k_grid:
            for dense_weight in dense_weight_grid:
                if not 0 <= dense_weight <= 1:
                    raise ValueError("Dense weights in the default grid must be between 0 and 1.")
                weights = {"bm25": 1.0 - dense_weight, "dense": dense_weight}
                fused = fuse_runs(paths, k=k, weights=weights, top_k=top_k)
                run_name = rrf_run_name(mode="weighted", k=k, weights=weights)
                write_fused_run(tmp_path, fused, run_name=run_name)
                scores = evaluate_run(qrels_path=qrels_path, run_path=tmp_path)
                if metric not in scores:
                    raise ValueError(f"Unknown metric: {metric}")
                row = {
                    "dataset": dataset_dir.name,
                    "metric": metric,
                    "score": float(scores[metric]),
                    "k": k,
                    "bm25_weight": weights["bm25"],
                    "dense_weight": weights["dense"],
                    "run": run_name,
                }
                if best is None or float(row["score"]) > float(best["score"]):
                    best = row

    if best is None:
        raise ValueError("No weighted RRF configuration was evaluated.")

    best_weights = {"bm25": float(best["bm25_weight"]), "dense": float(best["dense_weight"])}
    best_k = int(best["k"])
    output_path = fuse_dataset(
        dataset_dir=dataset_dir,
        bm25_runs=bm25_runs,
        dense_runs=dense_runs,
        output_root=output_root,
        mode="weighted",
        k=best_k,
        top_k=top_k,
        weights=best_weights,
        output_subdir=output_subdir,
    )
    best["run"] = str(output_path)
    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset name, or 'all'.")
    parser.add_argument("--bm25-runs", type=Path, default=DEFAULT_BM25_RUNS)
    parser.add_argument("--dense-runs", type=Path, default=DEFAULT_DENSE_RUNS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-subdir", help="Optional subdirectory under the RRF mode output.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--mode", choices=["simple", "weighted"], default="simple")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--tune", action="store_true", help="Tune weighted RRF k and dense/BM25 weights.")
    parser.add_argument("--k-grid", default=DEFAULT_K_GRID)
    parser.add_argument("--dense-weight-grid", default=DEFAULT_DENSE_WEIGHT_GRID)
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.prepared.exists():
        raise SystemExit(f"Prepared directory does not exist: {args.prepared}")

    try:
        datasets = dataset_dirs(args.prepared, args.dataset)
        if args.tune:
            k_grid = parse_number_list(args.k_grid, int)
            dense_weight_grid = parse_number_list(args.dense_weight_grid, float)
            rows = [
                tune_dataset(
                    dataset_dir=dataset_dir,
                    bm25_runs=args.bm25_runs,
                    dense_runs=args.dense_runs,
                    output_root=args.output,
                    k_grid=k_grid,
                    dense_weight_grid=dense_weight_grid,
                    top_k=args.top_k,
                    metric=args.metric,
                    output_subdir=args.output_subdir,
                )
                for dataset_dir in datasets
            ]
            write_tuning_report(rows, args.report)
            print(json.dumps(rows, indent=2, ensure_ascii=False))
            return

        weights = (
            {"bm25": 1.0, "dense": 1.0}
            if args.mode == "simple"
            else {"bm25": args.bm25_weight, "dense": args.dense_weight}
        )
        outputs = [
            str(
                fuse_dataset(
                    dataset_dir=dataset_dir,
                    bm25_runs=args.bm25_runs,
                    dense_runs=args.dense_runs,
                    output_root=args.output,
                    mode=args.mode,
                    k=args.k,
                    top_k=args.top_k,
                    weights=weights,
                    output_subdir=args.output_subdir,
                )
            )
            for dataset_dir in datasets
        ]
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
