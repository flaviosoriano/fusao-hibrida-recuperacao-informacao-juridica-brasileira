# RRF Fusion

This folder adds the hybrid first-stage fusion baselines for JurisRank-BR.
It consumes the existing BM25 and dense run files:

```text
outputs/runs/bm25/{dataset}/run.tsv
outputs/runs/dense/{model}/{dataset}/run.tsv
```

and writes evaluator-compatible fused runs:

```text
outputs/runs/rrf/{simple,weighted}/{dataset}/run.tsv
```

## Simple RRF

Mandatory baseline with equal BM25 and dense weights:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.fusion.rrf.run \
  --dataset all \
  --bm25-runs outputs/runs/bm25 \
  --dense-runs outputs/runs/dense/qwen3-embedding-4b \
  --mode simple
```

Score:

```text
score(d) = 1 / (k + rank_bm25(d)) + 1 / (k + rank_dense(d))
```

Default:

```text
k = 60
top_k = 1000
```

## Weighted RRF

Fixed weights:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.fusion.rrf.run \
  --dataset all \
  --bm25-runs outputs/runs/bm25 \
  --dense-runs outputs/runs/dense/qwen3-embedding-4b \
  --mode weighted \
  --k 60 \
  --bm25-weight 0.4 \
  --dense-weight 0.6
```

Score:

```text
score(d) =
  w_bm25  / (k + rank_bm25(d)) +
  w_dense / (k + rank_dense(d))
```

## Tune k and Weights

Best cost-benefit setup: tune only `k` and the dense/BM25 weight split.
The BM25 weight is computed as `1 - dense_weight`.

```bash
PYTHONPATH=src uv run python -m hybrid_jus.fusion.rrf.run \
  --dataset all \
  --bm25-runs outputs/runs/bm25 \
  --dense-runs outputs/runs/dense/qwen3-embedding-4b \
  --tune \
  --k-grid 10,20,60,100 \
  --dense-weight-grid 0.2,0.3,0.4,0.5,0.6,0.7,0.8 \
  --metric NDCG@10 \
  --report outputs/results/rrf/tuning.csv
```

The selected weighted runs are written to:

```text
outputs/runs/rrf/weighted/{dataset}/run.tsv
```

Evaluate the fused runs with the existing evaluator:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.evaluation.evaluate_runs \
  --runs outputs/runs/rrf/simple \
  --dataset all \
  --report outputs/results/rrf/simple_metrics.csv

PYTHONPATH=src uv run python -m hybrid_jus.evaluation.evaluate_runs \
  --runs outputs/runs/rrf/weighted \
  --dataset all \
  --report outputs/results/rrf/weighted_metrics.csv
```
