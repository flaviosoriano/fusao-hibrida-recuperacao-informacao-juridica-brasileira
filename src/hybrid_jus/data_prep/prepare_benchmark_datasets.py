#!/usr/bin/env python3
"""Prepare JUÁ benchmark datasets in a shared IR format."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("Missing dependency: install pyyaml to read the dataset config.") from exc

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise SystemExit(f"Invalid config file: {path}")
    return data


def load_hf_dataset(hf_id: str, config_name: str):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Missing dependency: install datasets to download Hugging Face datasets.") from exc

    return load_dataset(hf_id, config_name)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and str(value) == "nan":
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(str(item) for item in value if item is not None and str(item) != "nan")
    text = unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(?i)(?:^|\s)nan(?=\s|[.?!,;:]|$)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def first_existing(row: dict[str, Any], candidates: list[str], default: Any = "") -> Any:
    for candidate in candidates:
        if candidate in row and row[candidate] is not None:
            return row[candidate]
    return default


def combined_text(row: dict[str, Any], candidates: list[str]) -> str:
    parts = [clean_text(row.get(candidate)) for candidate in candidates if row.get(candidate) is not None]
    return "\n\n".join(part for part in parts if part)


def first_split(dataset_dict: Any) -> str:
    keys = list(dataset_dict.keys())
    if not keys:
        raise ValueError("Dataset has no splits.")
    if "test" in keys:
        return "test"
    if "train" in keys:
        return "train"
    return keys[0]


def row_id(row: dict[str, Any], candidates: list[str], fallback_prefix: str, index: int) -> str:
    value = first_existing(row, candidates)
    if value != "":
        return str(value)
    return f"{fallback_prefix}-{index}"


def normalize_corpus(rows: list[dict[str, Any]], mapping: dict[str, list[str]], dataset_name: str) -> list[dict[str, str]]:
    normalized = []
    for index, row in enumerate(rows):
        doc_id = row_id(row, mapping["doc_id"], f"{dataset_name}-doc", index)
        title = clean_text(first_existing(row, mapping.get("title", [])))
        text = combined_text(row, mapping["doc_text"])
        if text:
            normalized.append({"_id": doc_id, "title": title, "text": text})
    return normalized


def normalize_queries(rows: list[dict[str, Any]], mapping: dict[str, list[str]], dataset_name: str) -> list[dict[str, str]]:
    normalized = []
    for index, row in enumerate(rows):
        query_id = row_id(row, mapping["query_id"], f"{dataset_name}-query", index)
        text = combined_text(row, mapping["query_text"])
        if text:
            normalized.append({"_id": query_id, "text": text})
    return normalized


def normalize_score(value: Any) -> float:
    if value in (None, ""):
        return 1.0
    try:
        return float(value)
    except (TypeError, ValueError):
        normalized = clean_text(value).lower()
        if normalized in {"true", "relevant", "relevante", "sim", "yes"}:
            return 1.0
        if normalized in {"false", "irrelevant", "nao", "não", "no"}:
            return 0.0
        raise ValueError(f"Cannot parse relevance score: {value!r}")


def normalize_qrels(rows: list[dict[str, Any]], mapping: dict[str, list[str]]) -> list[dict[str, Any]]:
    normalized = []
    for row in rows:
        query_id = first_existing(row, mapping["qrel_query_id"])
        doc_id = first_existing(row, mapping["qrel_doc_id"])
        if query_id == "" or doc_id == "":
            continue
        score = normalize_score(first_existing(row, mapping.get("qrel_score", []), 1.0))
        normalized.append({"query-id": str(query_id), "corpus-id": str(doc_id), "score": score})
    return normalized


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_qrels(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query-id", "corpus-id", "score"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def split_validation(
    rows: list[dict[str, Any]],
    validation_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_query: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_query.setdefault(row["query-id"], []).append(row)

    query_ids = sorted(by_query)
    rng = random.Random(seed)
    rng.shuffle(query_ids)
    validation_count = max(1, int(round(len(query_ids) * validation_ratio))) if query_ids else 0
    validation_ids = set(query_ids[:validation_count])

    train = []
    validation = []
    for query_id in sorted(by_query):
        target = validation if query_id in validation_ids else train
        target.extend(by_query[query_id])
    return train, validation


def collect_rows(dataset_split: Any, sample_size: int | None) -> list[dict[str, Any]]:
    rows = []
    for index, row in enumerate(dataset_split):
        if sample_size is not None and index >= sample_size:
            break
        rows.append(dict(row))
    return rows


def prepare_dataset(
    name: str,
    spec: dict[str, Any],
    defaults: dict[str, Any],
    output_dir: Path,
    validation_ratio: float,
    seed: int,
    sample_size: int | None,
    dry_run: bool,
) -> dict[str, Any]:
    configs = defaults.get("configs", {}) | spec.get("configs", {})
    mapping = spec["field_mapping"]
    hf_id = spec["hf_id"]

    if dry_run:
        return {
            "name": name,
            "hf_id": hf_id,
            "configs": configs,
            "dry_run": True,
        }

    corpus_ds = load_hf_dataset(hf_id, configs["corpus"])
    queries_ds = load_hf_dataset(hf_id, configs["queries"])
    qrels_ds = load_hf_dataset(hf_id, configs["qrels"])

    corpus_split = first_split(corpus_ds)
    queries_split = first_split(queries_ds)

    corpus_rows = collect_rows(corpus_ds[corpus_split], sample_size)
    query_rows = collect_rows(queries_ds[queries_split], sample_size)

    corpus = normalize_corpus(corpus_rows, mapping, name)
    queries = normalize_queries(query_rows, mapping, name)

    dataset_dir = output_dir / "prepared" / name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(corpus, dataset_dir / "corpus.jsonl")
    write_jsonl(queries, dataset_dir / "queries.jsonl")

    split_counts = {}
    official_splits = spec.get("official_splits", {})
    for split_name in qrels_ds.keys():
        qrel_rows = collect_rows(qrels_ds[split_name], sample_size)
        qrels = normalize_qrels(qrel_rows, mapping)
        if name == "jua" and split_name == official_splits.get("train", "train"):
            write_qrels(qrels, dataset_dir / "qrels_train_full.tsv")
            train, validation = split_validation(qrels, validation_ratio, seed)
            write_qrels(train, dataset_dir / "qrels_train.tsv")
            write_qrels(validation, dataset_dir / "qrels_validation.tsv")
            split_counts["train_full"] = len(qrels)
            split_counts["train"] = len(train)
            split_counts["validation"] = len(validation)
        elif name == "jua" and split_name == official_splits.get("test", "test"):
            write_qrels(qrels, dataset_dir / "qrels_test.tsv")
            split_counts["test"] = len(qrels)
        else:
            output_name = "qrels_test.tsv" if split_name in {"test", "default", "train"} else f"qrels_{split_name}.tsv"
            write_qrels(qrels, dataset_dir / output_name)
            split_counts[output_name.removeprefix("qrels_").removesuffix(".tsv")] = len(qrels)

    return {
        "name": name,
        "display_name": spec.get("display_name", name),
        "hf_id": hf_id,
        "configs": configs,
        "corpus_split": corpus_split,
        "queries_split": queries_split,
        "documents": len(corpus),
        "queries": len(queries),
        "qrels": split_counts,
    }


def write_lockfile(output_dir: Path, config_path: Path, args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    lockfile = output_dir / "manifest.lock.json"
    lockfile.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "validation_ratio": args.validation_ratio,
        "seed": args.seed,
        "sample_size": args.sample_size,
        "datasets": results,
    }
    lockfile.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("benchmark_datasets.yaml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=None, help="Prepare only the first N rows per split.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config shape without downloading datasets.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_ratio < 1:
        raise SystemExit("--validation-ratio must be between 0 and 1.")

    config = load_yaml(args.config)
    defaults = config.get("defaults", {})
    datasets = config.get("datasets", {})
    if not datasets:
        raise SystemExit("No datasets configured.")

    results = []
    for name, spec in datasets.items():
        print(f"Preparing {name} from {spec['hf_id']}")
        result = prepare_dataset(
            name=name,
            spec=spec,
            defaults=defaults,
            output_dir=args.output,
            validation_ratio=args.validation_ratio,
            seed=args.seed,
            sample_size=args.sample_size,
            dry_run=args.dry_run,
        )
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))

    write_lockfile(args.output, args.config, args, results)


if __name__ == "__main__":
    main()
