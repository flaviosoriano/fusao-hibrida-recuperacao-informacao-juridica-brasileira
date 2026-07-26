#!/usr/bin/env python3
"""Rerank BM25 candidates with Qwen-style embedding models."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from tqdm import tqdm

from hybrid_jus.retrieval.bm25.io import read_corpus, read_queries, read_run
from hybrid_jus.retrieval.dense.chunking import Chunk, chunk_text
from hybrid_jus.retrieval.dense.io import read_chunks, read_json, write_chunks, write_dense_run, write_json
from hybrid_jus.retrieval.dense.retriever import QwenDenseEncoder, model_slug, query_instruction, stable_hash
from hybrid_jus.reranking.embedding.reranker import limit_candidates, rerank_candidates, run_name


DEFAULT_PREPARED_DIR = Path("artifacts/data/prepared")
DEFAULT_DATASET = "all"
DEFAULT_CANDIDATE_RUNS = Path("outputs/runs/bm25")
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_OUTPUT_DIR = Path("outputs/runs/rerank")
DEFAULT_CACHE_DIR = Path("artifacts/cache/rerank")
DEFAULT_CANDIDATE_TOP_K = 1000
DEFAULT_TOP_K = 100
DEFAULT_MAX_LENGTH = 8192
DEFAULT_OVERLAP_TOKENS = 256
DEFAULT_BATCH_SIZE = 8
DEFAULT_QUERY_BATCH_SIZE = 16
DEFAULT_DEVICE = "cuda"
DEFAULT_DTYPE = "bf16"


def dataset_dirs(prepared_dir: Path, dataset: str) -> list[Path]:
    if dataset == "all":
        return sorted(path for path in prepared_dir.iterdir() if path.is_dir())
    return [prepared_dir / dataset]


def source_fingerprint(
    dataset_dir: Path,
    candidate_run: Path,
    model_name: str,
    max_length: int,
    overlap_tokens: int,
    include_title: bool,
    candidate_doc_ids: set[str],
) -> str:
    parts = [model_name, str(max_length), str(overlap_tokens), f"include_title={include_title}", str(len(candidate_doc_ids))]
    for filename in ("corpus.jsonl", "queries.jsonl"):
        path = dataset_dir / filename
        stat = path.stat()
        parts.extend([filename, str(stat.st_size), str(stat.st_mtime_ns)])
    stat = candidate_run.stat()
    parts.extend([str(candidate_run), str(stat.st_size), str(stat.st_mtime_ns)])
    parts.extend(sorted(candidate_doc_ids))
    return stable_hash(parts)


def candidate_doc_ids(candidate_run: Path, candidate_top_k: int) -> set[str]:
    rankings = read_run(candidate_run)
    return {
        candidate.doc_id
        for ranking in rankings.values()
        for candidate in limit_candidates(ranking, candidate_top_k=candidate_top_k)
    }


def build_candidate_chunks(
    dataset_dir: Path,
    encoder: QwenDenseEncoder,
    doc_ids: set[str],
    max_length: int,
    overlap_tokens: int,
    include_title: bool,
) -> list[Chunk]:
    documents = {
        document.doc_id: document
        for document in read_corpus(dataset_dir / "corpus.jsonl", include_title=include_title)
        if document.doc_id in doc_ids
    }
    missing = sorted(doc_ids - set(documents))
    if missing:
        raise ValueError(f"{dataset_dir.name}: candidate docs missing from corpus: {missing[:5]}")

    chunks: list[Chunk] = []
    for document in tqdm(documents.values(), desc=f"Chunking candidates {dataset_dir.name}", unit="doc"):
        chunks.extend(
            chunk_text(
                doc_id=document.doc_id,
                text=document.text,
                tokenizer=encoder.tokenizer,
                max_tokens=max_length,
                overlap_tokens=overlap_tokens,
            )
        )
    if not chunks:
        raise ValueError(f"{dataset_dir}: no reranking chunks were produced.")
    return chunks


def load_or_encode_candidate_chunks(
    dataset_dir: Path,
    candidate_run: Path,
    cache_dir: Path,
    encoder: QwenDenseEncoder,
    doc_ids: set[str],
    max_length: int,
    overlap_tokens: int,
    batch_size: int,
    include_title: bool,
    force_reencode: bool,
):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for embedding reranking.") from exc

    fingerprint = source_fingerprint(
        dataset_dir=dataset_dir,
        candidate_run=candidate_run,
        model_name=encoder.model_name,
        max_length=max_length,
        overlap_tokens=overlap_tokens,
        include_title=include_title,
        candidate_doc_ids=doc_ids,
    )
    manifest_path = cache_dir / "manifest.json"
    chunks_path = cache_dir / "chunks.jsonl"
    embeddings_path = cache_dir / "chunk_embeddings.pt"

    if not force_reencode and manifest_path.exists() and chunks_path.exists() and embeddings_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("fingerprint") == fingerprint:
            chunks = read_chunks(chunks_path)
            embeddings = torch.load(embeddings_path, map_location=encoder.device)
            return chunks, embeddings

    chunks = build_candidate_chunks(
        dataset_dir=dataset_dir,
        encoder=encoder,
        doc_ids=doc_ids,
        max_length=max_length,
        overlap_tokens=overlap_tokens,
        include_title=include_title,
    )
    embeddings = encoder.encode([chunk.text for chunk in chunks], batch_size=batch_size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings.detach().cpu(), embeddings_path)
    write_chunks(chunks_path, chunks)
    write_json(
        manifest_path,
        {
            "fingerprint": fingerprint,
            "model": encoder.model_name,
            "candidate_run": str(candidate_run),
            "max_length": max_length,
            "overlap_tokens": overlap_tokens,
            "include_title": include_title,
            "candidate_doc_count": len(doc_ids),
            "chunk_count": len(chunks),
            "embedding_dim": int(embeddings.shape[1]),
        },
    )
    return chunks, embeddings


def chunk_indices_by_doc(chunks: list[Chunk]) -> dict[str, list[int]]:
    by_doc: dict[str, list[int]] = {}
    for index, chunk in enumerate(chunks):
        by_doc.setdefault(chunk.doc_id, []).append(index)
    return by_doc


def score_candidate_docs(
    query_embedding,
    chunk_embeddings,
    candidates,
    indices_by_doc: dict[str, list[int]],
) -> dict[str, float]:
    import torch

    candidate_indices = [
        index
        for candidate in candidates
        for index in indices_by_doc.get(candidate.doc_id, [])
    ]
    if not candidate_indices:
        return {}

    index_tensor = torch.tensor(candidate_indices, dtype=torch.long, device=query_embedding.device)
    selected_embeddings = chunk_embeddings.index_select(0, index_tensor)
    scores = selected_embeddings @ query_embedding
    scores_cpu = scores.float().cpu().tolist()

    scores_by_doc: dict[str, float] = {}
    offset = 0
    for candidate in candidates:
        doc_indices = indices_by_doc.get(candidate.doc_id, [])
        if not doc_indices:
            continue
        doc_scores = scores_cpu[offset : offset + len(doc_indices)]
        offset += len(doc_indices)
        scores_by_doc[candidate.doc_id] = max(doc_scores)
    return scores_by_doc


def retrieve_dataset(
    dataset_dir: Path,
    candidate_runs: Path,
    output_dir: Path,
    cache_root: Path,
    encoder: QwenDenseEncoder,
    candidate_top_k: int,
    top_k: int,
    max_length: int,
    overlap_tokens: int,
    batch_size: int,
    query_batch_size: int,
    include_title: bool,
    force_reencode: bool,
) -> Path:
    candidate_run = candidate_runs / dataset_dir.name / "run.tsv"
    if not candidate_run.exists():
        raise FileNotFoundError(f"Candidate run file does not exist: {candidate_run}")

    rankings = read_run(candidate_run)
    doc_ids = candidate_doc_ids(candidate_run, candidate_top_k=candidate_top_k)
    slug = model_slug(encoder.model_name)
    cache_dir = cache_root / slug / dataset_dir.name
    chunks, chunk_embeddings = load_or_encode_candidate_chunks(
        dataset_dir=dataset_dir,
        candidate_run=candidate_run,
        cache_dir=cache_dir,
        encoder=encoder,
        doc_ids=doc_ids,
        max_length=max_length,
        overlap_tokens=overlap_tokens,
        batch_size=batch_size,
        include_title=include_title,
        force_reencode=force_reencode,
    )
    chunk_embeddings = chunk_embeddings.to(encoder.device)
    indices_by_doc = chunk_indices_by_doc(chunks)

    queries = read_queries(dataset_dir / "queries.jsonl")
    query_texts = [query_instruction(query.text) for query in queries]
    query_embeddings = encoder.encode(query_texts, batch_size=query_batch_size)
    name = run_name(model_name=slug, candidate_top_k=candidate_top_k, top_k=top_k, max_length=max_length)
    output_path = output_dir / slug / dataset_dir.name / "run.tsv"

    def rows() -> Iterator[tuple[str, object]]:
        for query, query_embedding in tqdm(
            zip(queries, query_embeddings, strict=True),
            total=len(queries),
            desc=f"Reranking {dataset_dir.name}",
            unit="query",
        ):
            candidates = limit_candidates(rankings.get(query.query_id, []), candidate_top_k=candidate_top_k)
            scores_by_doc = score_candidate_docs(
                query_embedding=query_embedding,
                chunk_embeddings=chunk_embeddings,
                candidates=candidates,
                indices_by_doc=indices_by_doc,
            )
            for result in rerank_candidates(candidates=candidates, scores_by_doc=scores_by_doc, top_k=top_k):
                yield query.query_id, result

    write_dense_run(output_path, rows(), run_name=name)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset name, or 'all'.")
    parser.add_argument("--candidate-runs", type=Path, default=DEFAULT_CANDIDATE_RUNS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--candidate-top-k", type=int, default=DEFAULT_CANDIDATE_TOP_K)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--overlap-tokens", type=int, default=DEFAULT_OVERLAP_TOKENS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--query-batch-size", type=int, default=DEFAULT_QUERY_BATCH_SIZE)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument(
        "--dtype",
        default=DEFAULT_DTYPE,
        choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"],
    )
    parser.add_argument("--force-reencode", action="store_true")
    parser.add_argument(
        "--exclude-title",
        action="store_true",
        help="Encode only the corpus text field instead of title plus text.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.prepared.exists():
        raise SystemExit(f"Prepared directory does not exist: {args.prepared}")

    encoder = QwenDenseEncoder(model_name=args.model, device=args.device, dtype=args.dtype)
    datasets = dataset_dirs(args.prepared, args.dataset)
    for dataset_dir in tqdm(datasets, desc="Datasets", unit="dataset", disable=len(datasets) == 1):
        print(f"Running embedding rerank for {dataset_dir.name} with {args.model}", flush=True)
        run_path = retrieve_dataset(
            dataset_dir=dataset_dir,
            candidate_runs=args.candidate_runs,
            output_dir=args.output,
            cache_root=args.cache,
            encoder=encoder,
            candidate_top_k=args.candidate_top_k,
            top_k=args.top_k,
            max_length=args.max_length,
            overlap_tokens=args.overlap_tokens,
            batch_size=args.batch_size,
            query_batch_size=args.query_batch_size,
            include_title=not args.exclude_title,
            force_reencode=args.force_reencode,
        )
        print(f"Wrote {run_path}", flush=True)


if __name__ == "__main__":
    main()
