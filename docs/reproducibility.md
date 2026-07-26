# Protocolo de reprodução

Este documento registra o protocolo implementado para o artigo **“Fusão Híbrida para Recuperação de Informação Jurídica Brasileira”** (STIL 2026). Ele descreve a configuração reportada; não redistribui datasets, checkpoints ou resultados derivados.

## Benchmark e preparação

O pipeline normaliza cinco subconjuntos do benchmark JUÁ em `corpus.jsonl`, `queries.jsonl` e arquivos `qrels_*.tsv`:

| Identificador local | Fonte Hugging Face | Regime de recuperação |
| --- | --- | --- |
| `jua` | `ufca-llms/jua` | jurisprudência |
| `juris_tcu` | `ufca-llms/juris-tcu` | jurisprudência |
| `normas_tcu` | `ufca-llms/normas-tcu` | atos normativos |
| `ulysses_rf` | `ufca-llms/Ulysses-RFCorpus` | recuperação legislativa |
| `br_taxqa` | `ufca-llms/BR-TaxQA` | perguntas tributárias |

A preparação usa `--seed 42` e `--validation-ratio 0.1`. O split oficial de teste e os datasets externos são mantidos para avaliação final; a divisão local train/validation aplica-se somente quando prevista pela configuração de dados.

## Sistemas avaliados

### Recuperação lexical

O BM25 usa `k1=1.5`, `b=0.75` e retorna os top-1000 documentos por consulta. A tokenização Unicode preserva números e sequências contendo hífen, ponto ou barra, para não descartar citações normativas e identificadores jurídicos.

### Recuperação densa e reranqueamento

As configurações do artigo usam quatro modelos:

- `Qwen/Qwen3-Embedding-4B`;
- `Qwen/Qwen3-Embedding-8B`;
- `ufca-llms/Qwen3-Embedding-4B-jua-jurisprudencia`;
- `ufca-llms/Qwen3-Embedding-0.6B-jua-v2`.

A recuperação densa retorna top-1000. O reranqueamento bi-encoder recebe os top-1000 candidatos do BM25, substitui o score pelo score do modelo e escreve os top-100. As configurações experimentais usam CUDA, `bf16`, `batch_size=8` e `query_batch_size=16`; ajuste-os de acordo com a GPU disponível.

### Fusão híbrida

Para cada modelo denso, o RRF combina exatamente dois rankings: o BM25 e o run dense correspondente. A configuração reportada é RRF simples, sem calibração direta de scores, com `k=60` e peso 1.0 para cada ranking:

```text
RRF(d) = 1 / (60 + rank_BM25(d)) + 1 / (60 + rank_dense(d))
```

A fusão lê listas de top-1000 e grava top-100. Documentos ausentes em uma lista não recebem contribuição daquela lista; empates são resolvidos deterministicamente pelo identificador do documento.

## Avaliação e estatística

As métricas em corte 10 são NDCG@10, MRR@10, MAP@10 e Recall@10. As matrizes YAML definem 10.000 iterações e `alpha=0.05`.

A bateria estatística usa deltas por consulta entre tratamento e baseline. Para a configuração em lote que corresponde às comparações do artigo, o código produz:

- bootstrap pareado para intervalos de confiança de 95%;
- teste de randomização aproximada pareado unilateral (`treatment > baseline`);
- agregados por dataset, macro e macro estratificado;
- correção de Holm–Bonferroni por dataset e métrica.

A interpretação principal deve usar o agregado macro estratificado, que atribui o mesmo peso a cada coleção e evita que conjuntos com mais consultas dominem a conclusão.

## Execução

Instale o ambiente e prepare os dados conforme o [README](../README.md). Em seguida, use as matrizes para inspecionar e executar comandos de modo explícito:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_baselines.yaml plan

PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_rerank.yaml plan
```

Cada `run --run-id ...` gera um manifesto em `outputs/manifests/` com o comando, datasets, hostname, timestamp e commit Git observados na execução. Esses manifests são artefatos gerados e não são rastreados.

## Verificação de baixo custo

Sem baixar dados/modelos ou usar GPU, valide o formato das fontes e a construção dos comandos:

```bash
PYTHONPATH=src uv run python -m hybrid_jus.data_prep.prepare_benchmark_datasets --dry-run
PYTHONPATH=src uv run python -m hybrid_jus.experiments \
  --config experiments/jua_paper_rrf_vs_baselines.yaml plan
uv run pytest
```

A reprodução integral requer acesso aos datasets, checkpoints e uma GPU CUDA adequada. Variações de hardware, drivers e versões de dependências podem impedir reprodutibilidade bit a bit; `uv.lock`, as configurações YAML, os manifests gerados e esta documentação registram os elementos necessários para auditoria.
