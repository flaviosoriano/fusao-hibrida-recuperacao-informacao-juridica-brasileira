#!/usr/bin/env python3
"""Run the JurisRank-BR retrieval pipeline end to end."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hybrid_jus.pipeline.orchestrator import (
    DEFAULT_BM25_RUNS,
    DEFAULT_DATASET,
    DEFAULT_DENSE_CACHE,
    DEFAULT_DENSE_MODEL,
    DEFAULT_DENSE_RUNS,
    DEFAULT_RERANK_CACHE,
    DEFAULT_RERANK_RESULTS,
    DEFAULT_RERANK_RUNS,
    DEFAULT_FINAL_TOP_K,
    DEFAULT_K_GRID,
    DEFAULT_PREPARED_DIR,
    DEFAULT_REPORT,
    DEFAULT_RETRIEVAL_TOP_K,
    DEFAULT_RRF_K,
    DEFAULT_RRF_RUNS,
    DEFAULT_TUNE_METRIC,
    DEFAULT_DENSE_WEIGHT_GRID,
    PipelineConfig,
    run_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", choices=["rrf", "bm25-rerank"], default="rrf")
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset name, or 'all'.")
    parser.add_argument("--prepare-datasets", action="store_true")
    parser.add_argument("--sample-size", type=int, default=None)

    parser.add_argument("--bm25-runs", type=Path, default=DEFAULT_BM25_RUNS)
    parser.add_argument("--bm25-workers", type=int, default=0)

    parser.add_argument("--dense-runs", type=Path, default=DEFAULT_DENSE_RUNS)
    parser.add_argument("--dense-cache", type=Path, default=DEFAULT_DENSE_CACHE)
    parser.add_argument("--dense-model", default=DEFAULT_DENSE_MODEL)
    parser.add_argument("--dense-batch-size", type=int, default=8)
    parser.add_argument("--dense-query-batch-size", type=int, default=16)
    parser.add_argument("--dense-device", default="cuda")
    parser.add_argument(
        "--dense-dtype",
        default="bf16",
        choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"],
    )
    parser.add_argument("--force-reencode", action="store_true")

    parser.add_argument("--retrieval-top-k", type=int, default=DEFAULT_RETRIEVAL_TOP_K)
    parser.add_argument("--final-top-k", type=int, default=DEFAULT_FINAL_TOP_K)
    parser.add_argument("--candidate-top-k", type=int, default=DEFAULT_RETRIEVAL_TOP_K)

    parser.add_argument("--rerank-runs", type=Path, default=DEFAULT_RERANK_RUNS)
    parser.add_argument("--rerank-cache", type=Path, default=DEFAULT_RERANK_CACHE)
    parser.add_argument("--rerank-results", type=Path, default=DEFAULT_RERANK_RESULTS)
    parser.add_argument(
        "--rerank-model",
        default=DEFAULT_DENSE_MODEL,
        help="HF id or local path for BM25->embedding reranking.",
    )

    parser.add_argument("--rrf-runs", type=Path, default=DEFAULT_RRF_RUNS)
    parser.add_argument("--rrf-mode", choices=["simple", "weighted"], default="simple")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--tune-weighted-rrf", action="store_true")
    parser.add_argument("--tune-metric", default=DEFAULT_TUNE_METRIC)
    parser.add_argument("--k-grid", default=DEFAULT_K_GRID)
    parser.add_argument("--dense-weight-grid", default=DEFAULT_DENSE_WEIGHT_GRID)

    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        pipeline=args.pipeline,
        prepared=args.prepared,
        dataset=args.dataset,
        bm25_runs=args.bm25_runs,
        dense_runs=args.dense_runs,
        dense_cache=args.dense_cache,
        dense_model=args.dense_model,
        rerank_runs=args.rerank_runs,
        rerank_cache=args.rerank_cache,
        rerank_results=args.rerank_results,
        rerank_model=args.rerank_model,
        rrf_runs=args.rrf_runs,
        report=args.report,
        retrieval_top_k=args.retrieval_top_k,
        final_top_k=args.final_top_k,
        candidate_top_k=args.candidate_top_k,
        rrf_mode=args.rrf_mode,
        rrf_k=args.rrf_k,
        bm25_weight=args.bm25_weight,
        dense_weight=args.dense_weight,
        tune_weighted_rrf=args.tune_weighted_rrf,
        tune_metric=args.tune_metric,
        k_grid=args.k_grid,
        dense_weight_grid=args.dense_weight_grid,
        bm25_workers=args.bm25_workers,
        dense_batch_size=args.dense_batch_size,
        dense_query_batch_size=args.dense_query_batch_size,
        dense_device=args.dense_device,
        dense_dtype=args.dense_dtype,
        force_reencode=args.force_reencode,
        prepare_datasets=args.prepare_datasets,
        sample_size=args.sample_size,
        skip_existing=args.skip_existing,
        dry_run=args.dry_run,
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
