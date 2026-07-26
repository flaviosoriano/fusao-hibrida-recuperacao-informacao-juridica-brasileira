# JurisRank-BR

Código de reprodução para o artigo **“Fusão Híbrida para Recuperação de Informação Jurídica Brasileira”** (STIL 2026).

O projeto avalia recuperação lexical BM25, recuperação densa Qwen3-Embedding, reranqueamento bi-encoder e fusão lexical-semântica por Reciprocal Rank Fusion (RRF) em cinco coleções do benchmark JUÁ para recuperação jurídica brasileira.

## Componentes e protocolos implementados

O projeto disponibiliza os componentes utilizados nos experimentos reportados no artigo:

- BM25 como baseline esparso;
- Qwen/Qwen3-Embedding-4B e Qwen/Qwen3-Embedding-8B;
- `ufca-llms/Qwen3-Embedding-4B-jua-jurisprudencia` e `ufca-llms/Qwen3-Embedding-0.6B-jua-v2`;
- reranqueamento bi-encoder sobre os top-1000 candidatos do BM25;
- RRF simples, com `k=60` e pesos iguais;
- avaliação em NDCG@10, MRR@10, MAP@10 e Recall@10;
- testes estatísticos pareados e análise qualitativa de divergências.

Consulte [docs/reproducibility.md](docs/reproducibility.md) para o protocolo completo.

## Requisitos

- Python 3.10 ou superior;
- [uv](https://docs.astral.sh/uv/) para instalar dependências e executar comandos;
- CUDA compatível para reprodução dos experimentos densos/reranqueados em escala integral;
- acesso à internet para obter datasets e modelos hospedados no Hugging Face.

Instale as dependências, incluindo os grupos de desenvolvimento e avaliação:

```bash
uv sync --all-groups
```

## Dados

Os dados preparados, modelos, caches e resultados **não** são redistribuídos neste repositório. O arquivo [`src/hybrid_jus/data_prep/benchmark_datasets.yaml`](src/hybrid_jus/data_prep/benchmark_datasets.yaml) declara as fontes públicas de:

- `ufca-llms/jua`;
- `ufca-llms/juris-tcu`;
- `ufca-llms/normas-tcu`;
- `ufca-llms/Ulysses-RFCorpus`;
- `ufca-llms/BR-TaxQA`.

Cada pessoa que reproduzir os experimentos deve aceitar os termos de uso desses datasets e dos modelos empregados.

Verificação sem download:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.data_prep.prepare_benchmark_datasets --dry-run
```

Preparação completa e determinística dos dados:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.data_prep.prepare_benchmark_datasets \
  --output artifacts/data \
  --validation-ratio 0.1 \
  --seed 42

PYTHONPATH=src uv run python -m hybrid_jus.data_prep.validate_benchmark_datasets \
  --prepared artifacts/data/prepared \
  --lockfile artifacts/data/manifest.lock.json
```

Os arquivos normalizados são escritos em `artifacts/data/prepared/` e permanecem ignorados pelo Git.

## Matriz experimental do artigo

As matrizes de execução estão em:

- `experiments/jua_paper_rrf_vs_baselines.yaml`: BM25, dense, rerank, RRF e comparações principais;
- `experiments/jua_paper_rrf_vs_rerank.yaml`: comparações RRF versus reranqueamento.

Liste os comandos que cada matriz produz antes de executar qualquer experimento:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_baselines.yaml plan

PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_rerank.yaml plan
```

Exemplo de execução do BM25:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_baselines.yaml \
  run --run-id bm25
```

Depois de gerar os runs de BM25 e dense necessários, execute uma variante RRF:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_baselines.yaml \
  run --run-id rrf_qwen3_4b_ft_simple
```

Avalie os artefatos disponíveis e execute a bateria estatística configurada:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_baselines.yaml evaluate

PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_baselines.yaml stats
```

Os outputs são criados em `outputs/runs/`, `outputs/results/` e `outputs/manifests/`; todos permanecem fora do versionamento.

## Análise qualitativa

[`notebooks/qualitative_divergence_analysis.ipynb`](notebooks/qualitative_divergence_analysis.ipynb) identifica consultas em que BM25 e recuperação densa divergem e em que o RRF melhora a posição de um documento relevante. Ele requer dados preparados e runs em:

```text
artifacts/data/prepared/
outputs/runs/bm25/
outputs/runs/dense/
outputs/runs/rrf/simple/
```

O notebook grava candidatos e exemplos em `outputs/analysis/`, que é ignorado pelo Git. Para abri-lo em um ambiente Jupyter efêmero com as dependências do projeto:

```bash
uv run --with jupyter jupyter lab notebooks/qualitative_divergence_analysis.ipynb
```

## Testes

```bash
uv run pytest
```

## Citação e licença

O código é distribuído sob a [licença MIT](LICENSE). Use os metadados em
[`CITATION.cff`](CITATION.cff) para citar esta versão. Um DOI pode ser
acrescentado a uma futura release arquivada, caso seja atribuído.
