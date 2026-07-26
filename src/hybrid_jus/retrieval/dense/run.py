#!/usr/bin/env python3
"""Run dense retrieval over prepared JurisRank-BR benchmark datasets."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from pathlib import Path

from tqdm import tqdm

from hybrid_jus.retrieval.bm25.io import read_corpus, read_queries
from hybrid_jus.retrieval.dense.chunking import Chunk, chunk_text
from hybrid_jus.retrieval.dense.io import read_chunks, read_json, write_chunks, write_dense_run, write_json
from hybrid_jus.retrieval.dense.retriever import ChunkHit, QwenDenseEncoder, aggregate_chunk_hits, model_slug, query_instruction, stable_hash


DEFAULT_PREPARED_DIR = Path("artifacts/data/prepared")
DEFAULT_DATASET = "all"
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_OUTPUT_DIR = Path("outputs/runs/dense")
DEFAULT_CACHE_DIR = Path("artifacts/cache/dense")
DEFAULT_TOP_K = 1000
DEFAULT_CHUNK_TOP_K = 5000
DEFAULT_MAX_LENGTH = 8192
DEFAULT_OVERLAP_TOKENS = 256
DEFAULT_BATCH_SIZE = 8
DEFAULT_QUERY_BATCH_SIZE = 16
DEFAULT_SHARD_SIZE = 50000
DEFAULT_DEVICE = "cuda"
DEFAULT_DTYPE = "bf16"


def dataset_dirs(prepared_dir: Path, dataset: str) -> list[Path]:
    if dataset == "all":
        return sorted(path for path in prepared_dir.iterdir() if path.is_dir())
    return [prepared_dir / dataset]


def source_fingerprint(
    dataset_dir: Path,
    model_name: str,
    max_length: int,
    overlap_tokens: int,
    include_title: bool,
) -> str:
    parts = [model_name, str(max_length), str(overlap_tokens), f"include_title={include_title}"]
    for filename in ("corpus.jsonl", "queries.jsonl"):
        path = dataset_dir / filename
        stat = path.stat()
        parts.extend([filename, str(stat.st_size), str(stat.st_mtime_ns)])
    return stable_hash(parts)


def run_name(model_name: str, top_k: int, max_length: int) -> str:
    return f"dense_{model_slug(model_name)}_top-{top_k}_maxlen-{max_length}"


def build_chunks(
    dataset_dir: Path,
    encoder: QwenDenseEncoder,
    max_length: int,
    overlap_tokens: int,
    include_title: bool,
) -> list[Chunk]:
    documents = read_corpus(dataset_dir / "corpus.jsonl", include_title=include_title)
    chunks: list[Chunk] = []
    for document in tqdm(documents, desc=f"Chunking {dataset_dir.name}", unit="doc"):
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
        raise ValueError(f"{dataset_dir}: no dense chunks were produced.")
    return chunks


def load_or_encode_chunks(
    dataset_dir: Path,
    cache_dir: Path,
    encoder: QwenDenseEncoder,
    max_length: int,
    overlap_tokens: int,
    batch_size: int,
    include_title: bool,
    force_reencode: bool,
):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for dense retrieval.") from exc

    fingerprint = source_fingerprint(dataset_dir, encoder.model_name, max_length, overlap_tokens, include_title)
    manifest_path = cache_dir / "manifest.json"
    chunks_path = cache_dir / "chunks.jsonl"
    embeddings_path = cache_dir / "chunk_embeddings.pt"

    if not force_reencode and manifest_path.exists() and chunks_path.exists() and embeddings_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("fingerprint") == fingerprint:
            chunks = read_chunks(chunks_path)
            embeddings = torch.load(embeddings_path, map_location=encoder.device)
            return chunks, embeddings

    chunks = build_chunks(
        dataset_dir=dataset_dir,
        encoder=encoder,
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
            "max_length": max_length,
            "overlap_tokens": overlap_tokens,
            "include_title": include_title,
            "chunk_count": len(chunks),
            "embedding_dim": int(embeddings.shape[1]),
        },
    )
    return chunks, embeddings


def dense_search(
    query_embeddings,
    chunk_embeddings,
    chunks: Sequence[Chunk],
    top_k: int,
    chunk_top_k: int,
    shard_size: int,
) -> list[list[ChunkHit]]:
    import torch

    if chunk_top_k < top_k:
        raise ValueError("chunk_top_k must be greater than or equal to top_k.")

    chunk_embeddings = chunk_embeddings.to(query_embeddings.device)
    all_results: list[list[ChunkHit]] = []
    effective_chunk_top_k = min(chunk_top_k, len(chunks))
    for query_embedding in tqdm(query_embeddings, desc="Searching dense index", unit="query"):
        best_scores = torch.empty(0, device=query_embedding.device)
        best_indices = torch.empty(0, dtype=torch.long, device=query_embedding.device)

        for start in range(0, len(chunks), shard_size):
            end = min(start + shard_size, len(chunks))
            scores = chunk_embeddings[start:end] @ query_embedding
            local_k = min(effective_chunk_top_k, scores.numel())
            shard_scores, shard_indices = torch.topk(scores, k=local_k)
            shard_indices = shard_indices + start

            merged_scores = torch.cat([best_scores, shard_scores])
            merged_indices = torch.cat([best_indices, shard_indices])
            keep_k = min(effective_chunk_top_k, merged_scores.numel())
            best_scores, order = torch.topk(merged_scores, k=keep_k)
            best_indices = merged_indices[order]

        scores_cpu = best_scores.float().cpu().tolist()
        indices_cpu = best_indices.cpu().tolist()
        all_results.append(
            [
                ChunkHit(doc_id=chunks[index].doc_id, score=float(score))
                for score, index in zip(scores_cpu, indices_cpu, strict=True)
            ]
        )
    return all_results


def retrieve_dataset(
    dataset_dir: Path,
    output_dir: Path,
    cache_root: Path,
    encoder: QwenDenseEncoder,
    top_k: int,
    chunk_top_k: int,
    max_length: int,
    overlap_tokens: int,
    batch_size: int,
    query_batch_size: int,
    shard_size: int,
    include_title: bool,
    force_reencode: bool,
) -> Path:
    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    if not corpus_path.exists() or not queries_path.exists():
        raise FileNotFoundError(f"{dataset_dir}: missing corpus.jsonl or queries.jsonl")

    slug = model_slug(encoder.model_name)
    cache_dir = cache_root / slug / dataset_dir.name
    chunks, chunk_embeddings = load_or_encode_chunks(
        dataset_dir=dataset_dir,
        cache_dir=cache_dir,
        encoder=encoder,
        max_length=max_length,
        overlap_tokens=overlap_tokens,
        batch_size=batch_size,
        include_title=include_title,
        force_reencode=force_reencode,
    )

    queries = read_queries(queries_path)
    query_texts = [query_instruction(query.text) for query in queries]
    query_embeddings = encoder.encode(query_texts, batch_size=query_batch_size)
    chunk_hits = dense_search(
        query_embeddings=query_embeddings,
        chunk_embeddings=chunk_embeddings,
        chunks=chunks,
        top_k=top_k,
        chunk_top_k=chunk_top_k,
        shard_size=shard_size,
    )

    name = run_name(model_name=encoder.model_name, top_k=top_k, max_length=max_length)
    run_path = output_dir / slug / dataset_dir.name / "run.tsv"

    def rows() -> Iterator[tuple[str, object]]:
        for query, hits in zip(queries, chunk_hits, strict=True):
            for result in aggregate_chunk_hits(hits, top_k=top_k):
                yield query.query_id, result

    write_dense_run(run_path, rows(), run_name=name)
    return run_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Dataset name, or 'all'.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--chunk-top-k", type=int, default=DEFAULT_CHUNK_TOP_K)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--overlap-tokens", type=int, default=DEFAULT_OVERLAP_TOKENS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--query-batch-size", type=int, default=DEFAULT_QUERY_BATCH_SIZE)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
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
        print(f"Running dense retrieval for {dataset_dir.name} with {args.model}", flush=True)
        run_path = retrieve_dataset(
            dataset_dir=dataset_dir,
            output_dir=args.output,
            cache_root=args.cache,
            encoder=encoder,
            top_k=args.top_k,
            chunk_top_k=args.chunk_top_k,
            max_length=args.max_length,
            overlap_tokens=args.overlap_tokens,
            batch_size=args.batch_size,
            query_batch_size=args.query_batch_size,
            shard_size=args.shard_size,
            include_title=not args.exclude_title,
            force_reencode=args.force_reencode,
        )
        print(f"Wrote {run_path}", flush=True)


if __name__ == "__main__":
    main()
