"""Pure-Python BM25 sparse retriever."""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from tqdm import tqdm


TOKEN_RE = re.compile(r"[\w]+(?:[-./][\w]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenize Portuguese legal text while preserving citations and numbers."""
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


@dataclass(frozen=True)
class BM25Result:
    doc_id: str
    rank: int
    score: float


class BM25Index:
    def __init__(
        self,
        doc_ids: list[str],
        postings: dict[str, list[tuple[int, int]]],
        doc_lengths: list[int],
        avg_doc_length: float,
        idf: dict[str, float],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.doc_ids = doc_ids
        self.postings = postings
        self.doc_lengths = doc_lengths
        self.avg_doc_length = avg_doc_length
        self.idf = idf
        self.k1 = k1
        self.b = b

    @classmethod
    def from_documents(
        cls,
        documents: list[tuple[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
        show_progress: bool = False,
        description: str = "Indexing documents",
    ) -> "BM25Index":
        if k1 <= 0:
            raise ValueError("k1 must be positive.")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")
        if not documents:
            raise ValueError("Cannot build a BM25 index without documents.")

        doc_ids = []
        doc_lengths = []
        postings: dict[str, list[tuple[int, int]]] = {}
        iterable: Iterable[tuple[int, tuple[str, str]]] = enumerate(documents)
        if show_progress:
            iterable = tqdm(iterable, total=len(documents), desc=description, unit="doc")

        for doc_index, (doc_id, text) in iterable:
            tokens = tokenize(text)
            doc_ids.append(doc_id)
            doc_lengths.append(len(tokens))
            for term, frequency in Counter(tokens).items():
                postings.setdefault(term, []).append((doc_index, frequency))

        document_count = len(doc_ids)
        avg_doc_length = sum(doc_lengths) / document_count
        idf = {
            term: math.log(1 + (document_count - len(term_postings) + 0.5) / (len(term_postings) + 0.5))
            for term, term_postings in postings.items()
        }

        return cls(
            doc_ids=doc_ids,
            postings=postings,
            doc_lengths=doc_lengths,
            avg_doc_length=avg_doc_length,
            idf=idf,
            k1=k1,
            b=b,
        )

    def search(self, query: str, top_k: int = 1000) -> list[BM25Result]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        scores: dict[int, float] = {}
        for term, query_frequency in Counter(tokenize(query)).items():
            term_postings = self.postings.get(term)
            if not term_postings:
                continue
            idf = self.idf[term]
            for doc_index, term_frequency in term_postings:
                doc_length = self.doc_lengths[doc_index]
                norm = 1 - self.b + self.b * (doc_length / self.avg_doc_length)
                numerator = term_frequency * (self.k1 + 1)
                denominator = term_frequency + self.k1 * norm
                scores[doc_index] = scores.get(doc_index, 0.0) + query_frequency * idf * (numerator / denominator)

        if not scores:
            return []

        ranked = heapq.nsmallest(
            top_k,
            scores.items(),
            key=lambda item: (-item[1], self.doc_ids[item[0]]),
        )
        return [
            BM25Result(doc_id=self.doc_ids[doc_index], rank=rank, score=score)
            for rank, (doc_index, score) in enumerate(ranked, start=1)
        ]
