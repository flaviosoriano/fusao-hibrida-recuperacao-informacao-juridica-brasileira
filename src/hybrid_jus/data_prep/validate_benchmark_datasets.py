#!/usr/bin/env python3
"""Validate prepared JUÁ benchmark files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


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


def read_qrels(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "corpus-id", "score"}
        if set(reader.fieldnames or []) != required:
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path}: missing qrels columns: {sorted(missing)}")
        return [dict(row) for row in reader]


def duplicate_count(values: list[str]) -> int:
    return len(values) - len(set(values))


def validate_dataset(path: Path) -> dict[str, Any]:
    corpus_path = path / "corpus.jsonl"
    queries_path = path / "queries.jsonl"
    if not corpus_path.exists() or not queries_path.exists():
        raise ValueError(f"{path}: missing corpus.jsonl or queries.jsonl")

    corpus = read_jsonl(corpus_path)
    queries = read_jsonl(queries_path)
    corpus_ids = [str(row.get("_id", "")) for row in corpus]
    query_ids = [str(row.get("_id", "")) for row in queries]
    corpus_id_set = set(corpus_ids)
    query_id_set = set(query_ids)

    empty_docs = sum(1 for row in corpus if not str(row.get("text", "")).strip())
    empty_queries = sum(1 for row in queries if not str(row.get("text", "")).strip())

    qrel_reports = {}
    for qrels_path in sorted(path.glob("qrels_*.tsv")):
        rows = read_qrels(qrels_path)
        missing_queries = sorted({row["query-id"] for row in rows if row["query-id"] not in query_id_set})
        missing_docs = sorted({row["corpus-id"] for row in rows if row["corpus-id"] not in corpus_id_set})
        scores = []
        for row in rows:
            try:
                scores.append(float(row["score"]))
            except (TypeError, ValueError):
                scores.append(None)
        qrel_reports[qrels_path.name] = {
            "rows": len(rows),
            "unique_queries": len({row["query-id"] for row in rows}),
            "unique_documents": len({row["corpus-id"] for row in rows}),
            "missing_queries": len(missing_queries),
            "missing_documents": len(missing_docs),
            "score_min": min((score for score in scores if score is not None), default=None),
            "score_max": max((score for score in scores if score is not None), default=None),
            "invalid_scores": sum(1 for score in scores if score is None),
            "missing_query_examples": missing_queries[:5],
            "missing_document_examples": missing_docs[:5],
        }

    train_queries = set()
    validation_queries = set()
    if (path / "qrels_train.tsv").exists():
        train_queries = {row["query-id"] for row in read_qrels(path / "qrels_train.tsv")}
    if (path / "qrels_validation.tsv").exists():
        validation_queries = {row["query-id"] for row in read_qrels(path / "qrels_validation.tsv")}

    return {
        "dataset": path.name,
        "documents": len(corpus),
        "queries": len(queries),
        "duplicate_document_ids": duplicate_count(corpus_ids),
        "duplicate_query_ids": duplicate_count(query_ids),
        "empty_documents": empty_docs,
        "empty_queries": empty_queries,
        "qrels": qrel_reports,
        "train_validation_query_overlap": len(train_queries & validation_queries),
    }


def has_errors(report: dict[str, Any]) -> bool:
    if report["duplicate_document_ids"] or report["duplicate_query_ids"]:
        return True
    if report["empty_documents"] or report["empty_queries"]:
        return True
    if report["train_validation_query_overlap"]:
        return True
    for qrels in report["qrels"].values():
        if qrels["missing_queries"] or qrels["missing_documents"] or qrels["invalid_scores"]:
            return True
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("artifacts/data/prepared"))
    parser.add_argument("--lockfile", type=Path, default=Path("artifacts/data/manifest.lock.json"))
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.prepared.exists():
        raise SystemExit(f"Prepared directory does not exist: {args.prepared}")

    reports = []
    for dataset_dir in sorted(path for path in args.prepared.iterdir() if path.is_dir()):
        reports.append(validate_dataset(dataset_dir))

    payload = {
        "prepared": str(args.prepared),
        "lockfile": str(args.lockfile),
        "datasets": reports,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")

    failed = [report["dataset"] for report in reports if has_errors(report)]
    if failed:
        raise SystemExit(f"Validation failed for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
