"""I/O helpers for prepared IR datasets and run files."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .retriever import BM25Result


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str


@dataclass(frozen=True)
class Qrel:
    query_id: str
    doc_id: str
    score: float


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


def document_text(row: dict[str, Any], include_title: bool = True) -> str:
    title = str(row.get("title", "") or "").strip()
    text = str(row.get("text", "") or "").strip()
    if include_title and title and title not in text:
        return f"{title}\n\n{text}" if text else title
    return text


def read_corpus(path: Path, include_title: bool = True) -> list[Document]:
    documents = []
    for row in read_jsonl(path):
        doc_id = str(row.get("_id", "")).strip()
        text = document_text(row, include_title=include_title)
        if doc_id and text.strip():
            documents.append(Document(doc_id=doc_id, text=text))
    return documents


def read_queries(path: Path) -> list[Query]:
    queries = []
    for row in read_jsonl(path):
        query_id = str(row.get("_id", "")).strip()
        text = str(row.get("text", "") or "").strip()
        if query_id and text:
            queries.append(Query(query_id=query_id, text=text))
    return queries


def read_qrels(path: Path) -> list[Qrel]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "corpus-id", "score"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing qrels columns: {sorted(missing)}")

        qrels = []
        for row in reader:
            qrels.append(
                Qrel(
                    query_id=row["query-id"],
                    doc_id=row["corpus-id"],
                    score=float(row["score"]),
                )
            )
    return qrels


def write_run(
    path: Path,
    rows: Iterable[tuple[str, BM25Result]],
    run_name: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query-id", "corpus-id", "rank", "score", "run-name"],
            delimiter="\t",
        )
        writer.writeheader()
        for query_id, result in rows:
            writer.writerow(
                {
                    "query-id": query_id,
                    "corpus-id": result.doc_id,
                    "rank": result.rank,
                    "score": f"{result.score:.10f}",
                    "run-name": run_name,
                }
            )


def read_run(path: Path) -> dict[str, list[tuple[str, int, float]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "corpus-id", "rank", "score", "run-name"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing run columns: {sorted(missing)}")

        by_query: dict[str, list[tuple[str, int, float]]] = {}
        for row in reader:
            by_query.setdefault(row["query-id"], []).append(
                (row["corpus-id"], int(row["rank"]), float(row["score"]))
            )

    for query_id in by_query:
        by_query[query_id].sort(key=lambda item: item[1])
    return by_query
