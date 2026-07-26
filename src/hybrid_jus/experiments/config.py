"""Experiment matrix parsing and command construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hybrid_jus.retrieval.dense.retriever import model_slug


DEFAULT_DATASETS = ("br_taxqa", "jua", "juris_tcu", "normas_tcu", "ulysses_rf")
DEFAULT_METRICS = ("NDCG@10", "MRR@10", "MAP@10", "Recall@10")


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    kind: str
    dataset: str
    output: Path
    report: Path | None = None
    model: str | None = None
    cache: Path | None = None
    prepared: Path = Path("artifacts/data/prepared")
    top_k: int = 1000
    candidate_top_k: int = 1000
    final_top_k: int = 100
    device: str = "cuda"
    dtype: str = "bf16"
    batch_size: int = 8
    query_batch_size: int = 16
    workers: int = 0
    include_title: bool = True
    candidate_runs: Path = Path("outputs/runs/bm25")
    bm25_runs: Path = Path("outputs/runs/bm25")
    dense_runs: Path | None = None
    mode: str = "simple"
    k: int = 60
    output_subdir: str | None = None
    max_length: int = 512


@dataclass(frozen=True)
class ComparisonSpec:
    comparison_id: str
    baseline: str
    treatment: str
    report: Path
    per_query_report: Path
    metrics: tuple[str, ...] = DEFAULT_METRICS
    iterations: int = 10000
    alpha: float = 0.05
    dataset: str = "all"
    prepared: Path = Path("artifacts/data/prepared")


@dataclass(frozen=True)
class ExperimentConfig:
    path: Path
    datasets: tuple[str, ...]
    runs: tuple[RunSpec, ...]
    comparisons: tuple[ComparisonSpec, ...]

    def run_by_id(self, run_id: str) -> RunSpec:
        for run in self.runs:
            if run.run_id == run_id:
                return run
        raise KeyError(f"Unknown run-id: {run_id}")


def load_config(path: Path) -> ExperimentConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    defaults = data.get("defaults", {})
    datasets = tuple(data.get("datasets") or DEFAULT_DATASETS)
    runs = tuple(_parse_run(row, defaults) for row in data.get("runs", []))
    comparisons = tuple(_parse_comparison(row, defaults) for row in data.get("comparisons", []))
    _validate_unique_run_ids(runs)
    return ExperimentConfig(path=path, datasets=datasets, runs=runs, comparisons=comparisons)


def _path(value: str | Path | None, default: str | Path | None = None) -> Path | None:
    if value is None:
        value = default
    if value is None:
        return None
    return Path(value)


def _bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "sim"}:
            return True
        if normalized in {"0", "false", "no", "nao", "não"}:
            return False
    return bool(value)


def _parse_run(row: dict[str, Any], defaults: dict[str, Any]) -> RunSpec:
    kind = str(row["kind"])
    model = row.get("model")
    default_output = {
        "bm25": "outputs/runs/bm25",
        "dense": "outputs/runs/dense",
        "rerank": "outputs/runs/rerank",
        "rrf": "outputs/runs/rrf",
    }.get(kind)
    default_cache = {
        "dense": "artifacts/cache/dense",
        "rerank": "artifacts/cache/rerank",
    }.get(kind)
    return RunSpec(
        run_id=str(row["id"]),
        kind=kind,
        dataset=str(row.get("dataset", defaults.get("dataset", "all"))),
        output=_path(row.get("output"), default_output) or Path(default_output or "outputs/runs"),
        report=_path(row.get("report")),
        model=str(model) if model is not None else None,
        cache=_path(row.get("cache"), default_cache),
        prepared=_path(row.get("prepared"), defaults.get("prepared", "artifacts/data/prepared")) or Path("artifacts/data/prepared"),
        top_k=int(row.get("top_k", defaults.get("top_k", 1000))),
        candidate_top_k=int(row.get("candidate_top_k", defaults.get("candidate_top_k", 1000))),
        final_top_k=int(row.get("final_top_k", defaults.get("final_top_k", 100))),
        device=str(row.get("device", defaults.get("device", "cuda"))),
        dtype=str(row.get("dtype", defaults.get("dtype", "bf16"))),
        batch_size=int(row.get("batch_size", defaults.get("batch_size", 8))),
        query_batch_size=int(row.get("query_batch_size", defaults.get("query_batch_size", 16))),
        workers=int(row.get("workers", defaults.get("workers", 0))),
        include_title=_bool(row.get("include_title", defaults.get("include_title")), True),
        candidate_runs=_path(row.get("candidate_runs"), "outputs/runs/bm25") or Path("outputs/runs/bm25"),
        bm25_runs=_path(row.get("bm25_runs"), "outputs/runs/bm25") or Path("outputs/runs/bm25"),
        dense_runs=_path(row.get("dense_runs")),
        mode=str(row.get("mode", "simple")),
        k=int(row.get("k", 60)),
        output_subdir=str(row["output_subdir"]) if row.get("output_subdir") is not None else None,
        max_length=int(row.get("max_length", defaults.get("max_length", 512))),
    )


def _parse_comparison(row: dict[str, Any], defaults: dict[str, Any]) -> ComparisonSpec:
    comparison_id = str(row["id"])
    return ComparisonSpec(
        comparison_id=comparison_id,
        baseline=str(row["baseline"]),
        treatment=str(row["treatment"]),
        report=Path(row.get("report", f"outputs/results/comparisons/{comparison_id}.csv")),
        per_query_report=Path(
            row.get("per_query_report", f"outputs/results/comparisons/{comparison_id}_per_query.csv")
        ),
        metrics=tuple(row.get("metrics", defaults.get("metrics", DEFAULT_METRICS))),
        iterations=int(row.get("iterations", defaults.get("iterations", 10000))),
        alpha=float(row.get("alpha", defaults.get("alpha", 0.05))),
        dataset=str(row.get("dataset", defaults.get("dataset", "all"))),
        prepared=_path(row.get("prepared"), defaults.get("prepared", "artifacts/data/prepared")) or Path("artifacts/data/prepared"),
    )


def _validate_unique_run_ids(runs: tuple[RunSpec, ...]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for run in runs:
        if run.run_id in seen:
            duplicates.add(run.run_id)
        seen.add(run.run_id)
    if duplicates:
        raise ValueError(f"Duplicate run-id values: {sorted(duplicates)}")


def run_root(run: RunSpec) -> Path:
    if run.kind == "bm25":
        return run.output
    if run.kind in {"dense", "rerank"}:
        if not run.model:
            raise ValueError(f"{run.run_id}: {run.kind} run requires a model.")
        return run.output / model_slug(run.model)
    if run.kind == "rrf":
        root = run.output / run.mode
        if run.output_subdir:
            root = root / run.output_subdir
        return root
    raise ValueError(f"{run.run_id}: unsupported run kind {run.kind!r}")


def expected_run_files(run: RunSpec, datasets: tuple[str, ...]) -> list[Path]:
    names = datasets if run.dataset == "all" else (run.dataset,)
    root = run_root(run)
    return [root / name / "run.tsv" for name in names]


def build_run_command(run: RunSpec) -> list[str]:
    if run.kind == "bm25":
        command = [
            "python",
            "-m",
            "hybrid_jus.retrieval.bm25.run",
            "--prepared",
            str(run.prepared),
            "--dataset",
            run.dataset,
            "--output",
            str(run.output),
            "--top-k",
            str(run.top_k),
            "--workers",
            str(run.workers),
        ]
        if not run.include_title:
            command.append("--exclude-title")
        return command
    if run.kind == "dense":
        if run.model is None or run.cache is None:
            raise ValueError(f"{run.run_id}: dense run requires model and cache.")
        command = [
            "python",
            "-m",
            "hybrid_jus.retrieval.dense.run",
            "--prepared",
            str(run.prepared),
            "--dataset",
            run.dataset,
            "--model",
            run.model,
            "--output",
            str(run.output),
            "--cache",
            str(run.cache),
            "--top-k",
            str(run.top_k),
            "--batch-size",
            str(run.batch_size),
            "--query-batch-size",
            str(run.query_batch_size),
            "--device",
            run.device,
            "--dtype",
            run.dtype,
        ]
        if not run.include_title:
            command.append("--exclude-title")
        return command
    if run.kind == "rerank":
        if run.model is None or run.cache is None:
            raise ValueError(f"{run.run_id}: rerank run requires model and cache.")
        command = [
            "python",
            "-m",
            "hybrid_jus.reranking.embedding.run",
            "--prepared",
            str(run.prepared),
            "--dataset",
            run.dataset,
            "--candidate-runs",
            str(run.candidate_runs),
            "--model",
            run.model,
            "--output",
            str(run.output),
            "--cache",
            str(run.cache),
            "--candidate-top-k",
            str(run.candidate_top_k),
            "--top-k",
            str(run.final_top_k),
            "--batch-size",
            str(run.batch_size),
            "--query-batch-size",
            str(run.query_batch_size),
            "--device",
            run.device,
            "--dtype",
            run.dtype,
        ]
        if not run.include_title:
            command.append("--exclude-title")
        return command
    if run.kind == "rrf":
        dense_runs = run.dense_runs
        if dense_runs is None:
            raise ValueError(f"{run.run_id}: rrf run requires dense_runs.")
        command = [
            "python",
            "-m",
            "hybrid_jus.fusion.rrf.run",
            "--prepared",
            str(run.prepared),
            "--dataset",
            run.dataset,
            "--bm25-runs",
            str(run.bm25_runs),
            "--dense-runs",
            str(dense_runs),
            "--output",
            str(run.output),
            "--top-k",
            str(run.final_top_k),
            "--mode",
            run.mode,
            "--k",
            str(run.k),
        ]
        if run.output_subdir:
            command.extend(["--output-subdir", run.output_subdir])
        return command
    raise ValueError(f"{run.run_id}: unsupported run kind {run.kind!r}")


def build_evaluate_command(run: RunSpec) -> list[str]:
    if run.report is None:
        raise ValueError(f"{run.run_id}: no report path configured.")
    return [
        "python",
        "-m",
        "hybrid_jus.evaluation.evaluate_runs",
        "--prepared",
        str(run.prepared),
        "--dataset",
        run.dataset,
        "--runs",
        str(run_root(run)),
        "--report",
        str(run.report),
    ]


def build_stats_command(comparison: ComparisonSpec, runs_by_id: dict[str, RunSpec]) -> list[str]:
    baseline = runs_by_id[comparison.baseline]
    treatment = runs_by_id[comparison.treatment]
    return [
        "python",
        "-m",
        "hybrid_jus.evaluation.statistical_tests",
        "--prepared",
        str(comparison.prepared),
        "--dataset",
        comparison.dataset,
        "--baseline-runs",
        str(run_root(baseline)),
        "--treatment-runs",
        str(run_root(treatment)),
        "--metrics",
        *comparison.metrics,
        "--iterations",
        str(comparison.iterations),
        "--alpha",
        str(comparison.alpha),
        "--report",
        str(comparison.report),
        "--per-query-report",
        str(comparison.per_query_report),
    ]
