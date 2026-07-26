"""Embedding-based reranking helpers."""

from __future__ import annotations

from dataclasses import dataclass

from hybrid_jus.retrieval.dense.retriever import DenseResult


@dataclass(frozen=True)
class Candidate:
    doc_id: str
    rank: int
    score: float


def limit_candidates(ranking: list[tuple[str, int, float]], candidate_top_k: int) -> list[Candidate]:
    if candidate_top_k <= 0:
        raise ValueError("candidate_top_k must be positive.")
    return [
        Candidate(doc_id=doc_id, rank=rank, score=score)
        for doc_id, rank, score in sorted(ranking, key=lambda item: item[1])[:candidate_top_k]
    ]


def rerank_candidates(
    candidates: list[Candidate],
    scores_by_doc: dict[str, float],
    top_k: int,
) -> list[DenseResult]:
    """Rerank first-stage candidates by embedding score with deterministic ties."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    scored = [
        (candidate.doc_id, candidate.rank, scores_by_doc[candidate.doc_id])
        for candidate in candidates
        if candidate.doc_id in scores_by_doc
    ]
    ranked = sorted(scored, key=lambda item: (-item[2], item[1], item[0]))[:top_k]
    return [
        DenseResult(doc_id=doc_id, rank=rank, score=score)
        for rank, (doc_id, _candidate_rank, score) in enumerate(ranked, start=1)
    ]


def run_name(model_name: str, candidate_top_k: int, top_k: int, max_length: int) -> str:
    return f"bm25_rerank_{model_name}_cand-{candidate_top_k}_top-{top_k}_maxlen-{max_length}"
