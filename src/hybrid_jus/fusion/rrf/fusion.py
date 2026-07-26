"""Reciprocal Rank Fusion over compatible run files."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from hybrid_jus.retrieval.bm25.io import read_run


@dataclass(frozen=True)
class FusionResult:
    doc_id: str
    rank: int
    score: float


def normalize_weights(run_names: list[str], weights: dict[str, float] | None) -> dict[str, float]:
    if weights is None:
        return {name: 1.0 for name in run_names}

    missing = sorted(set(run_names) - set(weights))
    if missing:
        raise ValueError(f"Missing weights for runs: {missing}")

    normalized = {}
    for name in run_names:
        weight = float(weights[name])
        if weight < 0:
            raise ValueError("RRF weights must be non-negative.")
        normalized[name] = weight
    if sum(normalized.values()) <= 0:
        raise ValueError("At least one RRF weight must be positive.")
    return normalized


def fuse_runs(
    run_paths: dict[str, Path],
    k: int = 60,
    weights: dict[str, float] | None = None,
    top_k: int = 1000,
) -> dict[str, list[FusionResult]]:
    """Fuse run files with RRF.

    The score is sum(weight_i / (k + rank_i)) for every document retrieved by a
    source run. Equal weights produce the simple RRF baseline.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if not run_paths:
        raise ValueError("At least one run file is required.")

    names = list(run_paths)
    source_weights = normalize_weights(names, weights)
    runs = {name: read_run(path) for name, path in run_paths.items()}

    query_ids = sorted({query_id for run in runs.values() for query_id in run})
    fused: dict[str, list[FusionResult]] = {}
    for query_id in query_ids:
        scores: dict[str, float] = defaultdict(float)
        for name, run in runs.items():
            weight = source_weights[name]
            for doc_id, rank, _score in run.get(query_id, []):
                scores[doc_id] += weight / (k + rank)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        fused[query_id] = [
            FusionResult(doc_id=doc_id, rank=rank, score=score)
            for rank, (doc_id, score) in enumerate(ranked, start=1)
        ]
    return fused


def write_fused_run(path: Path, rows: dict[str, list[FusionResult]], run_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("query-id\tcorpus-id\trank\tscore\trun-name\n")
        for query_id in sorted(rows):
            for result in rows[query_id]:
                handle.write(
                    f"{query_id}\t{result.doc_id}\t{result.rank}\t{result.score:.10f}\t{run_name}\n"
                )


def rrf_run_name(mode: str, k: int, weights: dict[str, float]) -> str:
    weight_part = "_".join(f"{name}-{weight:g}" for name, weight in sorted(weights.items()))
    return f"rrf_{mode}_k-{k}_{weight_part}"

