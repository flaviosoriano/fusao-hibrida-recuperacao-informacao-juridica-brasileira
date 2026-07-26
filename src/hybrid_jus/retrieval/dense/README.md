# Dense Retriever

This folder implements the first dense retrieval baseline for JurisRank-BR.
It reads the prepared benchmark format and writes run files compatible with the
existing evaluator.

## Fast Architecture Test

```bash
PYTHONPATH=src uv run python -m hybrid_jus.retrieval.dense.run --dataset br_taxqa
```

Defaults:

```text
model = Qwen/Qwen3-Embedding-0.6B
device = cuda
dtype = bf16
top_k = 1000
max_length = 8192
overlap_tokens = 256
batch_size = 16
query_batch_size = 64
```

Output:

```text
outputs/runs/dense/qwen3-embedding-0-6b/{dataset}/run.tsv
```

Cache:

```text
artifacts/cache/dense/qwen3-embedding-0-6b/{dataset}/
```

## Strong Run

After the architecture is validated, use the larger model without changing code:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.retrieval.dense.run \
  --dataset all \
  --model Qwen/Qwen3-Embedding-8B \
  --batch-size 4 \
  --query-batch-size 16
```

## Evaluate

```bash
PYTHONPATH=src uv run --group eval python -m hybrid_jus.evaluation.evaluate_runs \
  --runs outputs/runs/dense/qwen3-embedding-0-6b \
  --dataset all \
  --report outputs/results/dense/qwen3-embedding-0-6b/metrics.csv
```
