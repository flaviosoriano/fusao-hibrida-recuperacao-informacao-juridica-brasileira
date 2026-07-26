#!/usr/bin/env python3
"""Run BM25 retrieval over prepared JurisRank-BR benchmark datasets."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

from tqdm import tqdm

from hybrid_jus.retrieval.bm25.io import read_corpus, read_queries, write_run
from hybrid_jus.retrieval.bm25.retriever import BM25Index, BM25Result


DEFAULT_PREPARED_DIR = Path("artifacts/data/prepared")
DEFAULT_DATASET = "all"
DEFAULT_OUTPUT_DIR = Path("outputs/runs/bm25")
DEFAULT_TOP_K = 1000
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
DEFAULT_WORKERS = 0

_WORKER_INDEX: BM25Index | None = None


def _init_worker(index: BM25Index) -> None:
    global _WORKER_INDEX
    _WORKER_INDEX = index


def _search_query(task: tuple[str, str, int]) -> tuple[str, list[BM25Result]]:
    query_id, query_text, top_k = task
    if _WORKER_INDEX is None:
        raise RuntimeError("BM25 worker was not initialized with an index.")
    return query_id, _WORKER_INDEX.search(query_text, top_k=top_k)


def dataset_dirs(prepared_dir: Path, dataset: str) -> list[Path]:
    if dataset == "all":
        return sorted(path for path in prepared_dir.iterdir() if path.is_dir())
    return [prepared_dir / dataset]


def resolve_workers(workers: int | None) -> int:
    if workers is None or workers == 0:
        return max((os.cpu_count() or 1) - 1, 1)
    if workers < 0:
        raise ValueError("workers must be zero or positive.")
    return workers


def query_chunksize(query_count: int, workers: int) -> int:
    return max(1, query_count // (workers * 4))


def run_name(k1: float, b: float, top_k: int) -> str:
    return f"bm25_k1-{k1:g}_b-{b:g}_top-{top_k}"


def retrieve_dataset(
    dataset_dir: Path,
    output_dir: Path,
    top_k: int,
    k1: float,
    b: float,
    include_title: bool,
    workers: int = 1,
) -> Path:
    workers = resolve_workers(workers)
    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    if not corpus_path.exists() or not queries_path.exists():
        raise FileNotFoundError(f"{dataset_dir}: missing corpus.jsonl or queries.jsonl")

    documents = read_corpus(corpus_path, include_title=include_title)
    queries = read_queries(queries_path)
    index = BM25Index.from_documents(
        [(doc.doc_id, doc.text) for doc in documents],
        k1=k1,
        b=b,
        show_progress=True,
        description=f"Indexing {dataset_dir.name}",
    )

    name = run_name(k1=k1, b=b, top_k=top_k)
    run_path = output_dir / dataset_dir.name / "run.tsv"

    def rows() -> Iterator[tuple[str, BM25Result]]:
        if workers == 1:
            for query in tqdm(queries, desc=f"Retrieving {dataset_dir.name}", unit="query"):
                for result in index.search(query.text, top_k=top_k):
                    yield query.query_id, result
            return

        tasks = [(query.query_id, query.text, top_k) for query in queries]
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(index,)) as executor:
            searched = executor.map(_search_query, tasks, chunksize=query_chunksize(len(tasks), workers))
            for query_id, results in tqdm(
                searched,
                total=len(tasks),
                desc=f"Retrieving {dataset_dir.name}",
                unit="query",
            ):
                for result in results:
                    yield query_id, result

    write_run(run_path, rows(), run_name=name)
    return run_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset name, or 'all'.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--k1", type=float, default=DEFAULT_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_B)
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Query worker processes. Use 0 for max(os.cpu_count() - 1, 1), or 1 for serial retrieval.",
    )
    parser.add_argument(
        "--exclude-title",
        action="store_true",
        help="Index only the corpus text field instead of title plus text.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        workers = resolve_workers(args.workers)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if not args.prepared.exists():
        raise SystemExit(f"Prepared directory does not exist: {args.prepared}")

    datasets = dataset_dirs(args.prepared, args.dataset)
    for dataset_dir in tqdm(datasets, desc="Datasets", unit="dataset", disable=len(datasets) == 1):
        print(f"Running BM25 for {dataset_dir.name} with {workers} worker(s)", flush=True)
        run_path = retrieve_dataset(
            dataset_dir=dataset_dir,
            output_dir=args.output,
            top_k=args.top_k,
            k1=args.k1,
            b=args.b,
            include_title=not args.exclude_title,
            workers=workers,
        )
        print(f"Wrote {run_path}", flush=True)


if __name__ == "__main__":
    main()
