"""GPU-first dense retriever implementation."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from sentence_transformers import SentenceTransformer


QUERY_INSTRUCTION = (
    "Instruct: Given a Brazilian Portuguese legal search query, retrieve relevant "
    "Brazilian legal documents, jurisprudence, norms, legislation, or tax-law answers.\n"
    "Query: {query}"
)


@dataclass(frozen=True)
class DenseResult:
    doc_id: str
    rank: int
    score: float


@dataclass(frozen=True)
class ChunkHit:
    doc_id: str
    score: float


def query_instruction(query: str) -> str:
    return QUERY_INSTRUCTION.format(query=query.strip())


def model_slug(model_name: str) -> str:
    slug = model_name.rsplit("/", maxsplit=1)[-1].lower()
    return slug.replace("_", "-").replace(".", "-")


def stable_hash(parts: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def aggregate_chunk_hits(hits: Sequence[ChunkHit], top_k: int) -> list[DenseResult]:
    """Aggregate chunk hits into document results using max chunk score."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    best_scores: dict[str, float] = {}
    for hit in hits:
        previous = best_scores.get(hit.doc_id)
        if previous is None or hit.score > previous:
            best_scores[hit.doc_id] = hit.score

    ranked = sorted(best_scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    return [
        DenseResult(doc_id=doc_id, rank=rank, score=score)
        for rank, (doc_id, score) in enumerate(ranked, start=1)
    ]


class QwenDenseEncoder:
    """Wrapper around SentenceTransformer for Qwen3 embeddings."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        dtype: str = "bf16",
        trust_remote_code: bool = True,
    ) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the default dense retriever but is not available.")

        torch_dtype = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }.get(dtype)
        if torch_dtype is None:
            raise ValueError(f"Unsupported dtype: {dtype}")

        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
            model_kwargs={"torch_dtype": torch_dtype},
        )

    @property
    def tokenizer(self):
        return self.model.tokenizer

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int,
        normalize: bool = True,
        show_progress_bar: bool = True,
    ):
        return self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=normalize,
            convert_to_tensor=True,
            show_progress_bar=show_progress_bar,
        )
