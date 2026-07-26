# JUÁ Dataset Preparation

This folder contains the files used to prepare the Brazilian legal information
retrieval benchmark datasets for JurisRank-BR.

The benchmark sources and local normalization rules are declared in
`benchmark_datasets.yaml`; the public experimental protocol is documented in
`docs/reproducibility.md`.

- `jua`: JUÁ-Juris, TCU curated jurisprudence, official train/test split.
- `juris_tcu`: JurisTCU, TCU jurisprudence excerpts, external evaluation.
- `normas_tcu`: NormasTCU, TCU normative acts, external evaluation.
- `ulysses_rf`: Ulysses-RFCorpus, legislative retrieval, external evaluation.
- `br_taxqa`: BR-TaxQA-R, question-driven tax-law retrieval, external evaluation.

Generated dataset files are written to `artifacts/data/` and intentionally
ignored by git.

## Prepare

```bash
PYTHONPATH=src uv run python -m hybrid_jus.data_prep.prepare_benchmark_datasets \
  --output artifacts/data \
  --validation-ratio 0.1 \
  --seed 42
```

Use `--sample-size` for a small smoke run.

```bash
PYTHONPATH=src uv run python -m hybrid_jus.data_prep.prepare_benchmark_datasets --sample-size 20
```

## Validate

```bash
PYTHONPATH=src uv run python -m hybrid_jus.data_prep.validate_benchmark_datasets \
  --prepared artifacts/data/prepared \
  --lockfile artifacts/data/manifest.lock.json
```

The validation script checks ID consistency, duplicate IDs, empty text, score
ranges, and local train/validation query overlap.

## Prepared Format

Each dataset is normalized to:

```text
corpus.jsonl
queries.jsonl
qrels_*.tsv
```

Corpus rows:

```json
{"_id": "DOC_ID", "title": "", "text": "document text"}
```

Query rows:

```json
{"_id": "QUERY_ID", "text": "query text"}
```

Qrels rows:

```text
query-id	corpus-id	score
```

For `jua`, the official training split is also split locally into train and
validation files for model selection. The official test split and all external
datasets must remain final-test data.
