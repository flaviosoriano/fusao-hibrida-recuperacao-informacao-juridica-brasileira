# Pipeline

This folder contains the end-to-end orchestration layer.

The root `main.py` runs the project in this order:

```text
BM25 retrieval
  -> dense retrieval
  -> RRF fusion
  -> final ranking evaluation
```

The final ranking is the fused RRF run:

```text
outputs/runs/rrf/{simple,weighted}/{dataset}/run.tsv
```

The final metrics report includes `NDCG@10`, `MRR@10`, and the other metrics
already supported by `hybrid_jus.evaluation.evaluate_runs`.

## BM25 -> Embedding Rerank

The BM25 reranking baseline uses BM25 as the first stage and reranks the
top-1000 candidates with a Qwen-compatible embedding model:

```bash
uv run python main.py \
  --pipeline bm25-rerank \
  --dataset all \
  --rerank-model Qwen/Qwen3-Embedding-4B \
  --candidate-top-k 1000 \
  --final-top-k 100
```

Reranked run files are written to:

```text
outputs/runs/rerank/{model_slug}/{dataset}/run.tsv
```

The integrated pipeline also writes paired BM25-vs-rerank statistical tests to:

```text
outputs/results/rerank/{model_slug}/statistical_tests.csv
outputs/results/rerank/{model_slug}/statistical_tests_per_query.csv
```

Fine-tuned checkpoints are passed explicitly through `--rerank-model` as a
Hugging Face id or local path.

## Run

```bash
uv run python main.py \
  --dataset all \
  --dense-model Qwen/Qwen3-Embedding-4B \
  --rrf-mode simple
```

If the prepared datasets do not exist yet:

```bash
uv run python main.py --prepare-datasets --dataset all
```

For a small smoke run:

```bash
uv run python main.py \
  --prepare-datasets \
  --sample-size 20 \
  --dataset br_taxqa \
  --retrieval-top-k 100 \
  --final-top-k 20
```

## Weighted RRF Tuning

```bash
uv run python main.py \
  --dataset all \
  --tune-weighted-rrf \
  --k-grid 10,20,60,100 \
  --dense-weight-grid 0.2,0.3,0.4,0.5,0.6,0.7,0.8 \
  --tune-metric NDCG@10
```

The final evaluation report defaults to:

```text
outputs/results/pipeline/final_metrics.csv
```
