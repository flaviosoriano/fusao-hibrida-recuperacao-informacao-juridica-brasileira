# BM25 Sparse Retriever

This folder implements the first sparse retrieval baseline for JurisRank-BR.
It reads the prepared benchmark format produced by `src/hybrid_jus/data_prep/` and
writes reusable run files for later dense retrieval, RRF fusion, and reranking.

## Input

Each dataset must live under `artifacts/data/prepared/{dataset}/` with:

```text
corpus.jsonl
queries.jsonl
qrels_*.tsv
```

Corpus rows use `_id`, `title`, and `text`. Query rows use `_id` and `text`.

## Retrieve

Run one dataset:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.retrieval.bm25.run --dataset br_taxqa
```

Run all prepared datasets:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.retrieval.bm25.run --dataset all
```

Control query-level multiprocessing:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.retrieval.bm25.run --dataset all --workers 1
```

Defaults:

```text
k1 = 1.5
b = 0.75
top_k = 1000
workers = max(os.cpu_count() - 1, 1)
```

Use `--workers 1` for serial retrieval. Parallel retrieval scores different
queries in separate worker processes, so large BM25 indexes can use more memory.

The output is written to:

```text
outputs/runs/bm25/{dataset}/run.tsv
```

with columns:

```text
query-id	corpus-id	rank	score	run-name
```

The CLI shows progress bars for dataset iteration, corpus indexing, and query
retrieval.

## Evaluate

```bash
PYTHONPATH=src uv run --group eval python -m hybrid_jus.retrieval.bm25.evaluate --dataset all
```

The evaluator reports:

```text
P@{1,3,5,10,20,50,100}
Recall@{1,3,5,10,20,50,100}
NDCG@{1,3,5,10,20,50,100}
MRR@{1,3,5,10,20,50,100}
MAP@{1,3,5,10,20,50,100}
```

The default report path is `outputs/results/bm25/metrics.csv`. When evaluating multiple
datasets, the report includes an `overall` row computed as the unweighted mean of each
metric across available dataset rows.

The BM25 evaluator is a compatibility wrapper around the generic run evaluator:

```bash
PYTHONPATH=src uv run --group eval python -m hybrid_jus.evaluation.evaluate_runs --runs outputs/runs/bm25 --dataset all
```
