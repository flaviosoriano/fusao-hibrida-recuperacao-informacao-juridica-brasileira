#!/usr/bin/env python3
"""Run paired statistical tests over per-query IR metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
import sys


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ir_measures
from ir_measures import AP, R, RR, nDCG

from hybrid_jus.evaluation.evaluate_runs import default_qrels, ir_qrels, ir_run
from hybrid_jus.experiments.config import ComparisonSpec, RunSpec, load_config, run_root

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional acceleration path
    np = None


DEFAULT_PREPARED_DIR = Path("artifacts/data/prepared")
DEFAULT_DATASET = "all"
DEFAULT_METRICS = ("NDCG@10", "MRR@10")
DEFAULT_ITERATIONS = 10000
DEFAULT_ALPHA = 0.05
DEFAULT_SEED = 13
DEFAULT_LEGACY_REPORT = Path("outputs/results/statistical_tests.csv")
DEFAULT_BATCH_CONFIG = Path("experiments/jua_paper_rrf_vs_rerank.yaml")
DEFAULT_BATCH_REPORT = Path("outputs/results/comparisons/rrf_vs_rerank/statistical_tests.csv")
DEFAULT_BATCH_PER_QUERY_REPORT = Path("outputs/results/comparisons/rrf_vs_rerank/statistical_tests_per_query.csv")
OVERALL_MICRO_DATASET = "overall_micro"
OVERALL_MACRO_DATASET = "overall_macro"
OVERALL_MACRO_STRATIFIED_DATASET = "overall_macro_stratified"
PRIMARY_METRIC = "NDCG@10"
METRIC_ORDER = ("NDCG@10", "MRR@10", "MAP@10", "Recall@10")

METRIC_MEASURES = {
    "NDCG@10": nDCG @ 10,
    "MRR@10": RR @ 10,
    "MAP@10": AP @ 10,
    "Recall@10": R @ 10,
}
METRIC_ALIASES = {metric.upper(): metric for metric in METRIC_MEASURES}


@dataclass(frozen=True)
class QueryScore:
    dataset: str
    query_id: str
    metric: str
    baseline: float
    treatment: float

    @property
    def delta(self) -> float:
        return self.treatment - self.baseline


@dataclass(frozen=True)
class ComparisonQueryScore:
    comparison: str
    dataset: str
    query_id: str
    metric: str
    rerank_system: str
    rrf_system: str
    rerank: float
    rrf: float

    @property
    def delta(self) -> float:
        return self.rrf - self.rerank


def dataset_dirs(prepared_dir: Path, dataset: str) -> list[Path]:
    if dataset == "all":
        return sorted(path for path in prepared_dir.iterdir() if path.is_dir())
    return [prepared_dir / dataset]


def parse_metrics(metric_names: Iterable[str]) -> dict[str, object]:
    measures = {}
    for name in metric_names:
        metric = METRIC_ALIASES.get(name.upper())
        if metric is None:
            supported = ", ".join(sorted(METRIC_MEASURES))
            raise ValueError(f"Unsupported metric {name!r}. Supported metrics: {supported}")
        measures[metric] = METRIC_MEASURES[metric]
    return measures


def query_ids(qrels_path: Path) -> list[str]:
    return sorted({qrel.query_id for qrel in ir_qrels(qrels_path)})


def per_query_metrics(qrels_path: Path, run_path: Path, measures: dict[str, object]) -> dict[str, dict[str, float]]:
    scores = {
        query_id: {metric: 0.0 for metric in measures}
        for query_id in query_ids(qrels_path)
    }
    labels_by_measure = {measure: label for label, measure in measures.items()}
    for metric in ir_measures.iter_calc(list(measures.values()), ir_qrels(qrels_path), ir_run(run_path)):
        scores.setdefault(metric.query_id, {})[labels_by_measure[metric.measure]] = float(metric.value)
    return scores


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        return 0.0
    if probability <= 0.0:
        return sorted_values[0]
    if probability >= 1.0:
        return sorted_values[-1]
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def bootstrap_mean_confidence_interval(
    deltas: list[float],
    iterations: int,
    rng: random.Random,
    confidence: float = 0.95,
) -> tuple[float, float]:
    if not deltas:
        return 0.0, 0.0
    observed = mean(deltas)
    if iterations <= 0:
        return observed, observed

    if np is not None:
        array = np.asarray(deltas, dtype=float)
        generator = np.random.default_rng(rng.randrange(2**63))
        samples = []
        chunk_size = 512
        for start in range(0, iterations, chunk_size):
            current = min(chunk_size, iterations - start)
            indexes = generator.integers(0, len(array), size=(current, len(array)))
            samples.extend(array[indexes].mean(axis=1).tolist())
        samples.sort()
        tail = (1.0 - confidence) / 2.0
        return percentile(samples, tail), percentile(samples, 1.0 - tail)

    sample_count = len(deltas)
    samples = []
    for _ in range(iterations):
        samples.append(mean([deltas[rng.randrange(sample_count)] for _ in range(sample_count)]))
    samples.sort()
    tail = (1.0 - confidence) / 2.0
    return percentile(samples, tail), percentile(samples, 1.0 - tail)


def paired_randomization_p_value(
    deltas: list[float],
    iterations: int,
    rng: random.Random,
    alternative: str = "two-sided",
) -> float:
    """Approximate randomization test for paired metric deltas."""
    if not deltas:
        return 1.0

    observed = mean(deltas)
    if alternative == "two-sided":
        threshold = abs(observed)
        if threshold == 0.0:
            return 1.0
    elif alternative == "greater":
        threshold = observed
    else:
        raise ValueError(f"Unsupported alternative {alternative!r}. Use 'two-sided' or 'greater'.")

    if np is not None and iterations > 0:
        array = np.asarray(deltas, dtype=float)
        generator = np.random.default_rng(rng.randrange(2**63))
        extreme = 0
        chunk_size = 512
        for start in range(0, iterations, chunk_size):
            current = min(chunk_size, iterations - start)
            signs = generator.choice((-1.0, 1.0), size=(current, len(array)))
            randomized_means = (signs * array).mean(axis=1)
            if alternative == "two-sided":
                extreme += int(np.count_nonzero(np.abs(randomized_means) >= threshold))
            else:
                extreme += int(np.count_nonzero(randomized_means >= threshold))
        return (extreme + 1) / (iterations + 1)

    extreme = 0
    for _ in range(iterations):
        randomized_mean = mean([delta if rng.random() < 0.5 else -delta for delta in deltas])
        if alternative == "two-sided":
            if abs(randomized_mean) >= threshold:
                extreme += 1
        elif randomized_mean >= threshold:
            extreme += 1
    return (extreme + 1) / (iterations + 1)


def stratified_macro_statistic(deltas_by_dataset: dict[str, list[float]]) -> float:
    dataset_means = [mean(deltas) for deltas in deltas_by_dataset.values() if deltas]
    return mean(dataset_means)


def stratified_macro_bootstrap_confidence_interval(
    deltas_by_dataset: dict[str, list[float]],
    iterations: int,
    rng: random.Random,
    confidence: float = 0.95,
) -> tuple[float, float]:
    populated = {dataset: deltas for dataset, deltas in deltas_by_dataset.items() if deltas}
    if not populated:
        return 0.0, 0.0

    observed = stratified_macro_statistic(populated)
    if iterations <= 0:
        return observed, observed

    if np is not None:
        arrays = [np.asarray(deltas, dtype=float) for deltas in populated.values()]
        generator = np.random.default_rng(rng.randrange(2**63))
        samples = []
        chunk_size = 512
        for start in range(0, iterations, chunk_size):
            current = min(chunk_size, iterations - start)
            chunk_values = np.zeros(current, dtype=float)
            for array in arrays:
                indexes = generator.integers(0, len(array), size=(current, len(array)))
                chunk_values += array[indexes].mean(axis=1)
            samples.extend((chunk_values / len(arrays)).tolist())
        samples.sort()
        tail = (1.0 - confidence) / 2.0
        return percentile(samples, tail), percentile(samples, 1.0 - tail)

    samples = []
    for _ in range(iterations):
        dataset_means = []
        for deltas in populated.values():
            sample_count = len(deltas)
            dataset_means.append(mean([deltas[rng.randrange(sample_count)] for _ in range(sample_count)]))
        samples.append(mean(dataset_means))
    samples.sort()
    tail = (1.0 - confidence) / 2.0
    return percentile(samples, tail), percentile(samples, 1.0 - tail)


def stratified_macro_randomization_p_value(
    deltas_by_dataset: dict[str, list[float]],
    iterations: int,
    rng: random.Random,
    alternative: str = "greater",
) -> float:
    populated = {dataset: deltas for dataset, deltas in deltas_by_dataset.items() if deltas}
    if not populated:
        return 1.0
    if alternative != "greater":
        raise ValueError(f"Unsupported alternative {alternative!r}. Use 'greater'.")

    observed = stratified_macro_statistic(populated)
    if np is not None:
        arrays = [np.asarray(deltas, dtype=float) for deltas in populated.values()]
        generator = np.random.default_rng(rng.randrange(2**63))
        extreme = 0
        chunk_size = 512
        for start in range(0, iterations, chunk_size):
            current = min(chunk_size, iterations - start)
            chunk_values = np.zeros(current, dtype=float)
            for array in arrays:
                signs = generator.choice((-1.0, 1.0), size=(current, len(array)))
                chunk_values += (signs * array).mean(axis=1)
            extreme += int(np.count_nonzero((chunk_values / len(arrays)) >= observed))
        return (extreme + 1) / (iterations + 1)

    extreme = 0
    for _ in range(iterations):
        randomized_dataset_means = []
        for deltas in populated.values():
            randomized_dataset_means.append(mean([delta if rng.random() < 0.5 else -delta for delta in deltas]))
        if mean(randomized_dataset_means) >= observed:
            extreme += 1
    return (extreme + 1) / (iterations + 1)


def summarize_scores(
    dataset: str,
    metric: str,
    scores: list[QueryScore],
    iterations: int,
    alpha: float,
    rng: random.Random,
) -> dict[str, int | float | str]:
    baseline_values = [score.baseline for score in scores]
    treatment_values = [score.treatment for score in scores]
    deltas = [score.delta for score in scores]
    baseline_mean = mean(baseline_values)
    treatment_mean = mean(treatment_values)
    delta = treatment_mean - baseline_mean
    p_value = paired_randomization_p_value(deltas, iterations=iterations, rng=rng, alternative="two-sided")

    return {
        "dataset": dataset,
        "metric": metric,
        "queries": len(scores),
        "baseline_mean": baseline_mean,
        "treatment_mean": treatment_mean,
        "delta": delta,
        "relative_delta_pct": (delta / baseline_mean * 100.0) if baseline_mean else 0.0,
        "p_value": p_value,
        "significant": p_value < alpha,
        "alpha": alpha,
        "treatment_wins": sum(1 for value in deltas if value > 0.0),
        "baseline_wins": sum(1 for value in deltas if value < 0.0),
        "ties": sum(1 for value in deltas if value == 0.0),
        "test": "paired_approximate_randomization_two_sided",
        "iterations": iterations,
    }


def summarize_macro_scores(
    metric: str,
    dataset_rows: list[dict[str, int | float | str]],
    iterations: int,
    alpha: float,
    rng: random.Random,
) -> dict[str, int | float | str]:
    baseline_values = [float(row["baseline_mean"]) for row in dataset_rows]
    treatment_values = [float(row["treatment_mean"]) for row in dataset_rows]
    deltas = [float(row["delta"]) for row in dataset_rows]
    baseline_mean = mean(baseline_values)
    treatment_mean = mean(treatment_values)
    delta = treatment_mean - baseline_mean
    p_value = paired_randomization_p_value(deltas, iterations=iterations, rng=rng, alternative="two-sided")

    return {
        "dataset": OVERALL_MACRO_DATASET,
        "metric": metric,
        "queries": len(dataset_rows),
        "baseline_mean": baseline_mean,
        "treatment_mean": treatment_mean,
        "delta": delta,
        "relative_delta_pct": (delta / baseline_mean * 100.0) if baseline_mean else 0.0,
        "p_value": p_value,
        "significant": p_value < alpha,
        "alpha": alpha,
        "treatment_wins": sum(1 for value in deltas if value > 0.0),
        "baseline_wins": sum(1 for value in deltas if value < 0.0),
        "ties": sum(1 for value in deltas if value == 0.0),
        "test": "paired_approximate_randomization_two_sided_dataset_macro",
        "iterations": iterations,
    }


def holm_adjusted_p_values(p_values: list[float]) -> list[float]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [1.0 for _ in p_values]
    running_max = 0.0
    total = len(indexed)
    for rank, (index, p_value) in enumerate(indexed, start=1):
        value = min((total - rank + 1) * p_value, 1.0)
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


def apply_holm_by_metric(rows: list[dict[str, int | float | str]]) -> list[dict[str, int | float | str]]:
    adjusted_rows = [dict(row) for row in rows]
    metrics = sorted({str(row["metric"]) for row in adjusted_rows})
    for metric in metrics:
        indexes = [index for index, row in enumerate(adjusted_rows) if row["metric"] == metric]
        adjusted_values = holm_adjusted_p_values([float(adjusted_rows[index]["p_value"]) for index in indexes])
        for index, adjusted_value in zip(indexes, adjusted_values, strict=True):
            adjusted_rows[index]["p_value_holm"] = adjusted_value
            adjusted_rows[index]["significant_holm"] = adjusted_value < float(adjusted_rows[index]["alpha"])
    return adjusted_rows


def apply_holm_by_dataset_and_metric(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    adjusted_rows = [dict(row) for row in rows]
    family_indexes: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(adjusted_rows):
        family_indexes[(str(row["dataset"]), str(row["metric"]))].append(index)

    for (dataset, metric), indexes in family_indexes.items():
        adjusted_values = holm_adjusted_p_values([float(adjusted_rows[index]["p_value"]) for index in indexes])
        family = f"{dataset}:{metric}"
        for index, adjusted_value in zip(indexes, adjusted_values, strict=True):
            adjusted_rows[index]["p_value_adjusted"] = adjusted_value
            adjusted_rows[index]["significant_adjusted"] = adjusted_value < float(adjusted_rows[index]["alpha"])
            adjusted_rows[index]["adjustment_method"] = "holm-bonferroni"
            adjusted_rows[index]["adjustment_family"] = family
    return adjusted_rows


def build_summary_rows(
    query_scores: list[QueryScore],
    measures: dict[str, object],
    iterations: int,
    alpha: float,
    rng: random.Random,
) -> list[dict[str, int | float | str]]:
    rows = []
    datasets = sorted({score.dataset for score in query_scores})

    for dataset in datasets:
        dataset_scores = [score for score in query_scores if score.dataset == dataset]
        for metric in measures:
            metric_scores = [score for score in dataset_scores if score.metric == metric]
            rows.append(
                summarize_scores(
                    dataset=dataset,
                    metric=metric,
                    scores=metric_scores,
                    iterations=iterations,
                    alpha=alpha,
                    rng=rng,
                )
            )

    if len(datasets) > 1:
        for metric in measures:
            metric_scores = [score for score in query_scores if score.metric == metric]
            rows.append(
                summarize_scores(
                    dataset=OVERALL_MICRO_DATASET,
                    metric=metric,
                    scores=metric_scores,
                    iterations=iterations,
                    alpha=alpha,
                    rng=rng,
                )
            )
            rows.append(
                summarize_macro_scores(
                    metric=metric,
                    dataset_rows=[row for row in rows if row["metric"] == metric and row["dataset"] in datasets],
                    iterations=iterations,
                    alpha=alpha,
                    rng=rng,
                )
            )

    return apply_holm_by_metric(rows)


def compare_dataset(
    dataset_dir: Path,
    baseline_runs: Path,
    treatment_runs: Path,
    measures: dict[str, object],
) -> list[QueryScore]:
    qrels_path = default_qrels(dataset_dir)
    baseline_run = baseline_runs / dataset_dir.name / "run.tsv"
    treatment_run = treatment_runs / dataset_dir.name / "run.tsv"
    if not baseline_run.exists():
        raise FileNotFoundError(f"Baseline run file does not exist: {baseline_run}")
    if not treatment_run.exists():
        raise FileNotFoundError(f"Treatment run file does not exist: {treatment_run}")

    baseline_scores = per_query_metrics(qrels_path, baseline_run, measures)
    treatment_scores = per_query_metrics(qrels_path, treatment_run, measures)

    rows = []
    for query_id in sorted(baseline_scores):
        for metric in measures:
            rows.append(
                QueryScore(
                    dataset=dataset_dir.name,
                    query_id=query_id,
                    metric=metric,
                    baseline=baseline_scores[query_id].get(metric, 0.0),
                    treatment=treatment_scores.get(query_id, {}).get(metric, 0.0),
                )
            )
    return rows


def seeded_rng(seed: int, *parts: str) -> random.Random:
    payload = "||".join((str(seed), *parts)).encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return random.Random(derived)


def metric_sort_key(metric: str) -> tuple[int, str]:
    if metric in METRIC_ORDER:
        return METRIC_ORDER.index(metric), metric
    return len(METRIC_ORDER), metric


def comparison_query_rows(scores: list[ComparisonQueryScore]) -> list[dict[str, object]]:
    rows = [
        {
            "comparison": score.comparison,
            "dataset": score.dataset,
            "query_id": score.query_id,
            "metric": score.metric,
            "rrf": score.rrf,
            "rerank": score.rerank,
            "delta": score.delta,
        }
        for score in scores
    ]
    rows.sort(key=lambda row: (str(row["comparison"]), str(row["dataset"]), str(row["query_id"]), metric_sort_key(str(row["metric"]))))
    return rows


def comparison_dataset_order(scores: list[ComparisonQueryScore]) -> list[str]:
    return sorted({score.dataset for score in scores})


def build_batch_row(
    comparison: str,
    dataset: str,
    metric: str,
    rerank_system: str,
    rrf_system: str,
    rerank_values: list[float],
    rrf_values: list[float],
    count_queries: int,
    paired_units: int,
    p_deltas: list[float],
    ci_deltas: list[float],
    wins: int,
    losses: int,
    ties: int,
    iterations: int,
    alpha: float,
    seed: int,
    test: str,
) -> dict[str, object]:
    delta_mean = mean([rrf - rerank for rerank, rrf in zip(rerank_values, rrf_values, strict=True)])
    ci_low, ci_high = bootstrap_mean_confidence_interval(
        ci_deltas,
        iterations=iterations,
        rng=seeded_rng(seed, comparison, dataset, metric, "bootstrap"),
    )
    p_value = paired_randomization_p_value(
        p_deltas,
        iterations=iterations,
        rng=seeded_rng(seed, comparison, dataset, metric, "permutation"),
        alternative="greater",
    )
    return {
        "comparison": comparison,
        "dataset": dataset,
        "metric": metric,
        "baseline_system": rerank_system,
        "treatment_system": rrf_system,
        "rerank_system": rerank_system,
        "rrf_system": rrf_system,
        "queries": count_queries,
        "paired_units": paired_units,
        "baseline_mean": mean(rerank_values),
        "treatment_mean": mean(rrf_values),
        "rerank_mean": mean(rerank_values),
        "rrf_mean": mean(rrf_values),
        "delta_mean": delta_mean,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_value": p_value,
        "p_value_adjusted": "",
        "significant_raw": p_value < alpha,
        "significant_adjusted": "",
        "alpha": alpha,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "test": test,
        "alternative": "greater",
        "bootstrap_iterations": iterations,
        "permutation_iterations": iterations,
        "adjustment_method": "",
        "adjustment_family": "",
        "metric_role": "primary" if metric == PRIMARY_METRIC else "secondary",
    }


def build_stratified_macro_batch_row(
    comparison: str,
    metric: str,
    rerank_system: str,
    rrf_system: str,
    scores_by_dataset: dict[str, list[ComparisonQueryScore]],
    iterations: int,
    alpha: float,
    seed: int,
) -> dict[str, object]:
    deltas_by_dataset = {
        dataset: [score.delta for score in dataset_scores]
        for dataset, dataset_scores in scores_by_dataset.items()
        if dataset_scores
    }
    rerank_means = [mean([score.rerank for score in dataset_scores]) for dataset_scores in scores_by_dataset.values() if dataset_scores]
    rrf_means = [mean([score.rrf for score in dataset_scores]) for dataset_scores in scores_by_dataset.values() if dataset_scores]
    all_scores = [score for dataset_scores in scores_by_dataset.values() for score in dataset_scores]
    delta_mean = stratified_macro_statistic(deltas_by_dataset)
    ci_low, ci_high = stratified_macro_bootstrap_confidence_interval(
        deltas_by_dataset,
        iterations=iterations,
        rng=seeded_rng(seed, comparison, OVERALL_MACRO_STRATIFIED_DATASET, metric, "bootstrap"),
    )
    p_value = stratified_macro_randomization_p_value(
        deltas_by_dataset,
        iterations=iterations,
        rng=seeded_rng(seed, comparison, OVERALL_MACRO_STRATIFIED_DATASET, metric, "permutation"),
        alternative="greater",
    )

    return {
        "comparison": comparison,
        "dataset": OVERALL_MACRO_STRATIFIED_DATASET,
        "metric": metric,
        "baseline_system": rerank_system,
        "treatment_system": rrf_system,
        "rerank_system": rerank_system,
        "rrf_system": rrf_system,
        "queries": len(all_scores),
        "paired_units": len(all_scores),
        "baseline_mean": mean(rerank_means),
        "treatment_mean": mean(rrf_means),
        "rerank_mean": mean(rerank_means),
        "rrf_mean": mean(rrf_means),
        "delta_mean": delta_mean,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_value": p_value,
        "p_value_adjusted": "",
        "significant_raw": p_value < alpha,
        "significant_adjusted": "",
        "alpha": alpha,
        "wins": sum(1 for score in all_scores if score.delta > 0.0),
        "losses": sum(1 for score in all_scores if score.delta < 0.0),
        "ties": sum(1 for score in all_scores if score.delta == 0.0),
        "test": "paired_approximate_randomization_one_sided_stratified_macro",
        "alternative": "greater",
        "bootstrap_iterations": iterations,
        "permutation_iterations": iterations,
        "adjustment_method": "",
        "adjustment_family": "",
        "metric_role": "primary" if metric == PRIMARY_METRIC else "secondary",
    }


def summarize_comparison(
    comparison: ComparisonSpec,
    scores: list[ComparisonQueryScore],
    metrics: tuple[str, ...],
    iterations: int,
    alpha: float,
    seed: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    datasets = comparison_dataset_order(scores)
    rerank_system = comparison.baseline
    rrf_system = comparison.treatment

    for dataset in datasets:
        dataset_scores = [score for score in scores if score.dataset == dataset]
        for metric in metrics:
            metric_scores = [score for score in dataset_scores if score.metric == metric]
            if not metric_scores:
                continue
            rows.append(
                build_batch_row(
                    comparison=comparison.comparison_id,
                    dataset=dataset,
                    metric=metric,
                    rerank_system=rerank_system,
                    rrf_system=rrf_system,
                    rerank_values=[score.rerank for score in metric_scores],
                    rrf_values=[score.rrf for score in metric_scores],
                    count_queries=len(metric_scores),
                    paired_units=len(metric_scores),
                    p_deltas=[score.delta for score in metric_scores],
                    ci_deltas=[score.delta for score in metric_scores],
                    wins=sum(1 for score in metric_scores if score.delta > 0.0),
                    losses=sum(1 for score in metric_scores if score.delta < 0.0),
                    ties=sum(1 for score in metric_scores if score.delta == 0.0),
                    iterations=iterations,
                    alpha=alpha,
                    seed=seed,
                    test="paired_approximate_randomization_one_sided",
                )
            )

    if len(datasets) <= 1:
        return rows

    for metric in metrics:
        metric_scores = [score for score in scores if score.metric == metric]
        if not metric_scores:
            continue
        rows.append(
            build_batch_row(
                comparison=comparison.comparison_id,
                dataset=OVERALL_MICRO_DATASET,
                metric=metric,
                rerank_system=rerank_system,
                rrf_system=rrf_system,
                rerank_values=[score.rerank for score in metric_scores],
                rrf_values=[score.rrf for score in metric_scores],
                count_queries=len(metric_scores),
                paired_units=len(metric_scores),
                p_deltas=[score.delta for score in metric_scores],
                ci_deltas=[score.delta for score in metric_scores],
                wins=sum(1 for score in metric_scores if score.delta > 0.0),
                losses=sum(1 for score in metric_scores if score.delta < 0.0),
                ties=sum(1 for score in metric_scores if score.delta == 0.0),
                iterations=iterations,
                alpha=alpha,
                seed=seed,
                test="paired_approximate_randomization_one_sided",
            )
        )

        dataset_rows = [row for row in rows if row["dataset"] in datasets and row["metric"] == metric]
        rows.append(
            build_batch_row(
                comparison=comparison.comparison_id,
                dataset=OVERALL_MACRO_DATASET,
                metric=metric,
                rerank_system=rerank_system,
                rrf_system=rrf_system,
                rerank_values=[float(row["rerank_mean"]) for row in dataset_rows],
                rrf_values=[float(row["rrf_mean"]) for row in dataset_rows],
                count_queries=len(metric_scores),
                paired_units=len(dataset_rows),
                p_deltas=[float(row["delta_mean"]) for row in dataset_rows],
                ci_deltas=[float(row["delta_mean"]) for row in dataset_rows],
                wins=sum(1 for score in metric_scores if score.delta > 0.0),
                losses=sum(1 for score in metric_scores if score.delta < 0.0),
                ties=sum(1 for score in metric_scores if score.delta == 0.0),
                iterations=iterations,
                alpha=alpha,
                seed=seed,
                test="paired_approximate_randomization_one_sided_dataset_macro",
            )
        )
        rows.append(
            build_stratified_macro_batch_row(
                comparison=comparison.comparison_id,
                metric=metric,
                rerank_system=rerank_system,
                rrf_system=rrf_system,
                scores_by_dataset={
                    dataset: [score for score in metric_scores if score.dataset == dataset]
                    for dataset in datasets
                },
                iterations=iterations,
                alpha=alpha,
                seed=seed,
            )
        )

    return rows


def collect_comparison_scores(
    comparison: ComparisonSpec,
    runs_by_id: dict[str, RunSpec],
    metric_names: tuple[str, ...],
    score_cache: dict[tuple[str, str, tuple[str, ...]], dict[str, dict[str, float]]] | None = None,
) -> list[ComparisonQueryScore]:
    baseline = runs_by_id.get(comparison.baseline)
    treatment = runs_by_id.get(comparison.treatment)
    if baseline is None:
        raise KeyError(f"Unknown baseline run-id for comparison {comparison.comparison_id}: {comparison.baseline}")
    if treatment is None:
        raise KeyError(f"Unknown treatment run-id for comparison {comparison.comparison_id}: {comparison.treatment}")

    measures = parse_metrics(metric_names)
    scores = []
    for dataset_dir in dataset_dirs(comparison.prepared, comparison.dataset):
        qrels_path = default_qrels(dataset_dir)
        baseline_run = run_root(baseline) / dataset_dir.name / "run.tsv"
        treatment_run = run_root(treatment) / dataset_dir.name / "run.tsv"
        if not baseline_run.exists():
            raise FileNotFoundError(f"Baseline run file does not exist: {baseline_run}")
        if not treatment_run.exists():
            raise FileNotFoundError(f"Treatment run file does not exist: {treatment_run}")

        metric_key = tuple(measures)
        baseline_key = (baseline.run_id, dataset_dir.name, metric_key)
        treatment_key = (treatment.run_id, dataset_dir.name, metric_key)
        if score_cache is not None and baseline_key in score_cache:
            baseline_scores = score_cache[baseline_key]
        else:
            baseline_scores = per_query_metrics(qrels_path, baseline_run, measures)
            if score_cache is not None:
                score_cache[baseline_key] = baseline_scores
        if score_cache is not None and treatment_key in score_cache:
            treatment_scores = score_cache[treatment_key]
        else:
            treatment_scores = per_query_metrics(qrels_path, treatment_run, measures)
            if score_cache is not None:
                score_cache[treatment_key] = treatment_scores

        for query_id in sorted(baseline_scores):
            for metric in measures:
                rerank = baseline_scores[query_id].get(metric, 0.0)
                rrf = treatment_scores.get(query_id, {}).get(metric, 0.0)
                scores.append(
                    ComparisonQueryScore(
                        comparison=comparison.comparison_id,
                        dataset=dataset_dir.name,
                        query_id=query_id,
                        metric=metric,
                        rerank_system=comparison.baseline,
                        rrf_system=comparison.treatment,
                        rerank=rerank,
                        rrf=rrf,
                    )
                )
    return scores


def batch_dataset_sort_key(dataset: str, dataset_order: list[str]) -> tuple[int, str]:
    if dataset in dataset_order:
        return dataset_order.index(dataset), dataset
    return len(dataset_order), dataset


def build_batch_reports(
    config_path: Path,
    metric_override: tuple[str, ...] | None = None,
    iterations_override: int | None = None,
    alpha_override: float | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    config = load_config(config_path)
    runs_by_id = {run.run_id: run for run in config.runs}

    summary_rows: list[dict[str, object]] = []
    query_rows: list[dict[str, object]] = []
    dataset_order = list(config.datasets) + [OVERALL_MICRO_DATASET, OVERALL_MACRO_DATASET, OVERALL_MACRO_STRATIFIED_DATASET]
    comparison_order = [comparison.comparison_id for comparison in config.comparisons]
    score_cache: dict[tuple[str, str, tuple[str, ...]], dict[str, dict[str, float]]] = {}

    for comparison in config.comparisons:
        metrics = metric_override or comparison.metrics
        scores = collect_comparison_scores(comparison, runs_by_id=runs_by_id, metric_names=metrics, score_cache=score_cache)
        query_rows.extend(comparison_query_rows(scores))
        summary_rows.extend(
            summarize_comparison(
                comparison=comparison,
                scores=scores,
                metrics=metrics,
                iterations=iterations_override if iterations_override is not None else comparison.iterations,
                alpha=alpha_override if alpha_override is not None else comparison.alpha,
                seed=seed,
            )
        )

    summary_rows = apply_holm_by_dataset_and_metric(summary_rows)
    summary_rows.sort(
        key=lambda row: (
            comparison_order.index(str(row["comparison"])),
            batch_dataset_sort_key(str(row["dataset"]), dataset_order),
            metric_sort_key(str(row["metric"])),
        )
    )
    query_rows.sort(
        key=lambda row: (
            comparison_order.index(str(row["comparison"])),
            batch_dataset_sort_key(str(row["dataset"]), dataset_order),
            str(row["query_id"]),
            metric_sort_key(str(row["metric"])),
        )
    )
    return summary_rows, query_rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    delimiter = "\t" if path.suffix == ".tsv" else ","
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Config-driven RRF-vs-rerank batch mode.")
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset name, or 'all'.")
    parser.add_argument("--baseline-runs", type=Path)
    parser.add_argument("--treatment-runs", type=Path)
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--per-query-report", type=Path)
    parser.add_argument("--quiet", action="store_true", help="Print only a compact execution summary.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.config is None and (args.baseline_runs is None or args.treatment_runs is None):
        raise SystemExit("Either --config or both --baseline-runs and --treatment-runs must be provided.")
    if args.config is not None and (args.baseline_runs is not None or args.treatment_runs is not None):
        raise SystemExit("Use either --config or the legacy --baseline-runs/--treatment-runs arguments, not both.")


def run_legacy_mode(args: argparse.Namespace) -> list[dict[str, int | float | str]]:
    measures = parse_metrics(args.metrics or DEFAULT_METRICS)
    rng = random.Random(args.seed)
    query_scores = [
        score
        for dataset_dir in dataset_dirs(args.prepared, args.dataset)
        for score in compare_dataset(
            dataset_dir=dataset_dir,
            baseline_runs=args.baseline_runs,
            treatment_runs=args.treatment_runs,
            measures=measures,
        )
    ]

    summary_rows = build_summary_rows(
        query_scores=query_scores,
        measures=measures,
        iterations=args.iterations if args.iterations is not None else DEFAULT_ITERATIONS,
        alpha=args.alpha if args.alpha is not None else DEFAULT_ALPHA,
        rng=rng,
    )

    summary_fieldnames = [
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
    write_csv(args.report or DEFAULT_LEGACY_REPORT, summary_rows, summary_fieldnames)

    if args.per_query_report is not None:
        write_csv(
            args.per_query_report,
            [
                {
                    "dataset": score.dataset,
                    "query_id": score.query_id,
                    "metric": score.metric,
                    "baseline": score.baseline,
                    "treatment": score.treatment,
                    "delta": score.delta,
                }
                for score in query_scores
            ],
            ["dataset", "query_id", "metric", "baseline", "treatment", "delta"],
        )

    return summary_rows


def run_batch_mode(args: argparse.Namespace) -> list[dict[str, object]]:
    summary_rows, query_rows = build_batch_reports(
        config_path=args.config or DEFAULT_BATCH_CONFIG,
        metric_override=tuple(args.metrics) if args.metrics is not None else None,
        iterations_override=args.iterations,
        alpha_override=args.alpha,
        seed=args.seed,
    )
    summary_fieldnames = [
        "comparison",
        "dataset",
        "metric",
        "baseline_system",
        "treatment_system",
        "rerank_system",
        "rrf_system",
        "queries",
        "paired_units",
        "baseline_mean",
        "treatment_mean",
        "rerank_mean",
        "rrf_mean",
        "delta_mean",
        "ci95_low",
        "ci95_high",
        "p_value",
        "p_value_adjusted",
        "significant_raw",
        "significant_adjusted",
        "alpha",
        "wins",
        "losses",
        "ties",
        "test",
        "alternative",
        "bootstrap_iterations",
        "permutation_iterations",
        "adjustment_method",
        "adjustment_family",
        "metric_role",
    ]
    query_fieldnames = ["comparison", "dataset", "query_id", "metric", "rrf", "rerank", "delta"]
    write_csv(args.report or DEFAULT_BATCH_REPORT, summary_rows, summary_fieldnames)
    write_csv(args.per_query_report or DEFAULT_BATCH_PER_QUERY_REPORT, query_rows, query_fieldnames)
    return summary_rows


def main() -> None:
    args = parse_args()
    validate_args(args)
    try:
        if args.config is not None:
            summary_rows = run_batch_mode(args)
        else:
            summary_rows = run_legacy_mode(args)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc

    if args.quiet:
        print(json.dumps({"rows": len(summary_rows)}, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(summary_rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
