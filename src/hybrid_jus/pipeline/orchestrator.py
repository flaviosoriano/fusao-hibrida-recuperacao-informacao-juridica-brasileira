"""Command orchestration for the JurisRank-BR pipeline."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from hybrid_jus.retrieval.dense.retriever import model_slug


DEFAULT_PREPARED_DIR = Path("artifacts/data/prepared")
DEFAULT_DATASET = "all"
DEFAULT_BM25_RUNS = Path("outputs/runs/bm25")
DEFAULT_DENSE_RUNS = Path("outputs/runs/dense")
DEFAULT_DENSE_CACHE = Path("artifacts/cache/dense")
DEFAULT_DENSE_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_RRF_RUNS = Path("outputs/runs/rrf")
DEFAULT_RERANK_RUNS = Path("outputs/runs/rerank")
DEFAULT_RERANK_CACHE = Path("artifacts/cache/rerank")
DEFAULT_RERANK_RESULTS = Path("outputs/results/rerank")
DEFAULT_REPORT = Path("outputs/results/pipeline/final_metrics.csv")
DEFAULT_RRF_K = 60
DEFAULT_RETRIEVAL_TOP_K = 1000
DEFAULT_FINAL_TOP_K = 100
DEFAULT_TUNE_METRIC = "NDCG@10"
DEFAULT_K_GRID = "10,20,60,100"
DEFAULT_DENSE_WEIGHT_GRID = "0.2,0.3,0.4,0.5,0.6,0.7,0.8"

SUMMARY_METRICS = ("NDCG@10", "MRR@10", "Recall@10", "MAP@10", "P@10")
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"


@dataclass(frozen=True)
class PipelineConfig:
    pipeline: str = "rrf"
    prepared: Path = DEFAULT_PREPARED_DIR
    dataset: str = DEFAULT_DATASET
    bm25_runs: Path = DEFAULT_BM25_RUNS
    dense_runs: Path = DEFAULT_DENSE_RUNS
    dense_cache: Path = DEFAULT_DENSE_CACHE
    dense_model: str = DEFAULT_DENSE_MODEL
    rrf_runs: Path = DEFAULT_RRF_RUNS
    rerank_runs: Path = DEFAULT_RERANK_RUNS
    rerank_cache: Path = DEFAULT_RERANK_CACHE
    rerank_results: Path = DEFAULT_RERANK_RESULTS
    rerank_model: str = DEFAULT_DENSE_MODEL
    report: Path = DEFAULT_REPORT
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    final_top_k: int = DEFAULT_FINAL_TOP_K
    candidate_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    rrf_mode: str = "simple"
    rrf_k: int = DEFAULT_RRF_K
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    tune_weighted_rrf: bool = False
    tune_metric: str = DEFAULT_TUNE_METRIC
    k_grid: str = DEFAULT_K_GRID
    dense_weight_grid: str = DEFAULT_DENSE_WEIGHT_GRID
    bm25_workers: int = 0
    dense_batch_size: int = 8
    dense_query_batch_size: int = 16
    dense_device: str = "cuda"
    dense_dtype: str = "bf16"
    include_title: bool = True
    force_reencode: bool = False
    prepare_datasets: bool = False
    sample_size: int | None = None
    skip_existing: bool = False
    dry_run: bool = False

    @property
    def dense_model_runs(self) -> Path:
        return self.dense_runs / model_slug(self.dense_model)

    @property
    def final_runs(self) -> Path:
        return self.rrf_runs / ("weighted" if self.tune_weighted_rrf else self.rrf_mode)

    @property
    def rerank_model_runs(self) -> Path:
        return self.rerank_runs / model_slug(self.rerank_model)

    @property
    def evaluation_runs(self) -> Path:
        if self.pipeline == "bm25-rerank":
            return self.rerank_model_runs
        return self.final_runs

    @property
    def rerank_model_results(self) -> Path:
        return self.rerank_results / model_slug(self.rerank_model)


def python_module(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(SRC_DIR)
    current = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{current}" if current else src_path
    return env


def dataset_names(prepared: Path, dataset: str) -> list[str]:
    if dataset == "all":
        if not prepared.exists():
            return []
        return sorted(path.name for path in prepared.iterdir() if path.is_dir())
    return [dataset]


def expected_runs(root: Path, prepared: Path, dataset: str) -> list[Path]:
    return [root / name / "run.tsv" for name in dataset_names(prepared, dataset)]


def all_exist(paths: list[Path]) -> bool:
    return bool(paths) and all(path.exists() for path in paths)


def build_commands(config: PipelineConfig) -> list[tuple[str, list[str]]]:
    commands: list[tuple[str, list[str]]] = []

    if config.prepare_datasets:
        prepare_cmd = python_module(
            "hybrid_jus.data_prep.prepare_benchmark_datasets",
            "--output",
            str(config.prepared.parent),
        )
        if config.sample_size is not None:
            prepare_cmd.extend(["--sample-size", str(config.sample_size)])
        commands.append(("prepare", prepare_cmd))

    bm25_cmd = python_module(
        "hybrid_jus.retrieval.bm25.run",
        "--prepared",
        str(config.prepared),
        "--dataset",
        config.dataset,
        "--output",
        str(config.bm25_runs),
        "--top-k",
        str(config.retrieval_top_k),
        "--workers",
        str(config.bm25_workers),
    )
    if not config.include_title:
        bm25_cmd.append("--exclude-title")
    commands.append(("bm25", bm25_cmd))

    if config.pipeline == "bm25-rerank":
        rerank_cmd = python_module(
            "hybrid_jus.reranking.embedding.run",
            "--prepared",
            str(config.prepared),
            "--dataset",
            config.dataset,
            "--candidate-runs",
            str(config.bm25_runs),
            "--model",
            config.rerank_model,
            "--output",
            str(config.rerank_runs),
            "--cache",
            str(config.rerank_cache),
            "--candidate-top-k",
            str(config.candidate_top_k),
            "--top-k",
            str(config.final_top_k),
            "--batch-size",
            str(config.dense_batch_size),
            "--query-batch-size",
            str(config.dense_query_batch_size),
            "--device",
            config.dense_device,
            "--dtype",
            config.dense_dtype,
        )
        if not config.include_title:
            rerank_cmd.append("--exclude-title")
        if config.force_reencode:
            rerank_cmd.append("--force-reencode")
        commands.append(("rerank", rerank_cmd))
    elif config.pipeline == "rrf":
        dense_cmd = python_module(
            "hybrid_jus.retrieval.dense.run",
            "--prepared",
            str(config.prepared),
            "--dataset",
            config.dataset,
            "--model",
            config.dense_model,
            "--output",
            str(config.dense_runs),
            "--cache",
            str(config.dense_cache),
            "--top-k",
            str(config.retrieval_top_k),
            "--batch-size",
            str(config.dense_batch_size),
            "--query-batch-size",
            str(config.dense_query_batch_size),
            "--device",
            config.dense_device,
            "--dtype",
            config.dense_dtype,
        )
        if not config.include_title:
            dense_cmd.append("--exclude-title")
        if config.force_reencode:
            dense_cmd.append("--force-reencode")
        commands.append(("dense", dense_cmd))

        rrf_cmd = python_module(
            "hybrid_jus.fusion.rrf.run",
            "--prepared",
            str(config.prepared),
            "--dataset",
            config.dataset,
            "--bm25-runs",
            str(config.bm25_runs),
            "--dense-runs",
            str(config.dense_model_runs),
            "--output",
            str(config.rrf_runs),
            "--top-k",
            str(config.final_top_k),
        )
        if config.tune_weighted_rrf:
            rrf_cmd.extend(
                [
                    "--tune",
                    "--metric",
                    config.tune_metric,
                    "--k-grid",
                    config.k_grid,
                    "--dense-weight-grid",
                    config.dense_weight_grid,
                    "--report",
                    str(config.report.parent / "weighted_rrf_tuning.csv"),
                ]
            )
        else:
            rrf_cmd.extend(["--mode", config.rrf_mode, "--k", str(config.rrf_k)])
            if config.rrf_mode == "weighted":
                rrf_cmd.extend(
                    [
                        "--bm25-weight",
                        str(config.bm25_weight),
                        "--dense-weight",
                        str(config.dense_weight),
                    ]
                )
        commands.append(("rrf", rrf_cmd))
    else:
        raise ValueError(f"Unsupported pipeline: {config.pipeline}")

    evaluate_cmd = python_module(
        "hybrid_jus.evaluation.evaluate_runs",
        "--prepared",
        str(config.prepared),
        "--runs",
        str(config.evaluation_runs),
        "--dataset",
        config.dataset,
        "--report",
        str(config.report),
    )
    commands.append(("evaluate", evaluate_cmd))
    if config.pipeline == "bm25-rerank":
        stats_cmd = python_module(
            "hybrid_jus.evaluation.statistical_tests",
            "--prepared",
            str(config.prepared),
            "--dataset",
            config.dataset,
            "--baseline-runs",
            str(config.bm25_runs),
            "--treatment-runs",
            str(config.rerank_model_runs),
            "--metrics",
            "NDCG@10",
            "MRR@10",
            "MAP@10",
            "Recall@10",
            "--report",
            str(config.rerank_model_results / "statistical_tests.csv"),
            "--per-query-report",
            str(config.rerank_model_results / "statistical_tests_per_query.csv"),
        )
        commands.append(("statistical-tests", stats_cmd))
    return commands


def should_skip_step(step: str, config: PipelineConfig) -> bool:
    if not config.skip_existing:
        return False
    if step == "bm25":
        return all_exist(expected_runs(config.bm25_runs, config.prepared, config.dataset))
    if step == "dense":
        return all_exist(expected_runs(config.dense_model_runs, config.prepared, config.dataset))
    if step == "rrf":
        return all_exist(expected_runs(config.final_runs, config.prepared, config.dataset))
    if step == "rerank":
        return all_exist(expected_runs(config.rerank_model_runs, config.prepared, config.dataset))
    if step == "evaluate":
        return config.report.exists()
    if step == "statistical-tests":
        return (config.rerank_model_results / "statistical_tests.csv").exists()
    return False


def run_command(step: str, command: list[str], dry_run: bool) -> None:
    printable = " ".join(command)
    print(f"\n[{step}] {printable}", flush=True)
    if dry_run:
        return
    subprocess.run(command, check=True, env=subprocess_env())


def run_pipeline(config: PipelineConfig) -> None:
    if not config.dry_run and not config.prepare_datasets and not config.prepared.exists():
        raise SystemExit(
            f"Prepared directory does not exist: {config.prepared}. "
            "Run with --prepare-datasets or prepare the datasets first."
        )

    for step, command in build_commands(config):
        if should_skip_step(step, config):
            print(f"\n[{step}] skipping; expected output already exists", flush=True)
            continue
        run_command(step, command, dry_run=config.dry_run)

    if not config.dry_run and config.report.exists():
        print_metric_summary(config.report)


def read_metric_rows(report: Path) -> list[dict[str, str]]:
    delimiter = "\t" if report.suffix == ".tsv" else ","
    with report.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def print_metric_summary(report: Path) -> None:
    rows = read_metric_rows(report)
    print("\nFinal ranking metrics", flush=True)
    print(json.dumps(select_summary_metrics(rows), indent=2, ensure_ascii=False), flush=True)


def select_summary_metrics(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    summary = []
    for row in rows:
        selected = {"dataset": row["dataset"], "queries": row["queries"]}
        for metric in SUMMARY_METRICS:
            if metric in row:
                selected[metric] = row[metric]
        summary.append(selected)
    return summary
