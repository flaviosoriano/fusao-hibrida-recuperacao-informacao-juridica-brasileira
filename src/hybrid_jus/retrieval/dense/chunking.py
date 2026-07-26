"""Token-window chunking for long legal documents."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    chunk_index: int
    token_start: int
    token_end: int
    text: str


def chunk_text(
    doc_id: str,
    text: str,
    tokenizer: TokenizerLike,
    max_tokens: int = 8192,
    overlap_tokens: int = 256,
) -> list[Chunk]:
    """Split a document into deterministic overlapping tokenizer windows."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens cannot be negative.")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens.")

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []

    chunks: list[Chunk] = []
    step = max_tokens - overlap_tokens
    start = 0
    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))
        chunk_text_value = tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()
        if chunk_text_value:
            chunk_index = len(chunks)
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}::chunk-{chunk_index}",
                    chunk_index=chunk_index,
                    token_start=start,
                    token_end=end,
                    text=chunk_text_value,
                )
            )
        if end == len(token_ids):
            break
        start += step
    return chunks
