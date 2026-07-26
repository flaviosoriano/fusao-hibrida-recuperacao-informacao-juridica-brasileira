"""Dense retrieval utilities for JurisRank-BR."""

from .chunking import Chunk, chunk_text
from .retriever import DenseResult, aggregate_chunk_hits, query_instruction

__all__ = ["Chunk", "DenseResult", "aggregate_chunk_hits", "chunk_text", "query_instruction"]
