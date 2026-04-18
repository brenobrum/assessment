# mkt-be

API FastAPI com agente de marketing (pydantic-ai), memória local e RAG via Qdrant.

## Requisitos

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (recomendado) ou pip
- Variáveis em `.env` (ver `app/infra/config/env.py`): pelo menos `OPENAI_API_KEY` para embeddings, chat e avaliação com juiz LLM.

## Execução local

```bash
cd mkt-be
uv sync
uv run fastapi dev main.py
```

Outros alvos úteis estão no `Makefile` (Qdrant, migração, etc.).

## Avaliação RAG (pydantic_evals)

Métricas implementadas:

- **Faithfulness** — a resposta candidata está sustentada pelos *chunks* recuperados (juiz LLM com saída estruturada).
- **Answer relevance** — a resposta endereça a pergunta (a resposta esperada no dataset guia a intenção, sem exigir match literal).

Os pares **pergunta / resposta esperada** (e também resposta candidata + chunks para o juiz de faithfulness) estão em:

`app/application/agent/evals/data/rag_eval_pairs.json`

### Como rodar

```bash
cd mkt-be
uv sync
# Avaliação completa (chama OpenAI para o juiz)
uv run python -m app.application.agent.evals.run_rag_eval

# Smoke test sem API (scores fixos de stub)
uv run python -m app.application.agent.evals.run_rag_eval --stub

# Outro arquivo de casos
uv run python -m app.application.agent.evals.run_rag_eval --pairs caminho/para/casos.json
```

Testes unitários dos evaluators (juiz injetável):

```bash
uv run python -m pytest app/application/agent/evals/rag_evaluators_test.py -q
```

### Pares usados (pergunta → resposta esperada)

| # | Caso | Pergunta | Resposta esperada |
|---|------|----------|-------------------|
| 1 | jul_discount_grounded | Qual desconto oferecemos em julho? | 10% de desconto em todos os planos de assinatura durante julho. |
| 2 | jul_discount_hallucination | Qual desconto oferecemos em julho? | 10% de desconto em todos os planos de assinatura durante julho. |
| 3 | trial_length_grounded | Quantos dias dura o trial gratuito? | 14 dias de trial gratuito. |
| 4 | trial_length_wrong | Quantos dias dura o trial gratuito? | 14 dias de trial gratuito. |
| 5 | newsletter_frequency | Com que frequência enviamos newsletter? | Uma vez por semana, às terças-feiras. |
| 6 | newsletter_off_topic | Com que frequência enviamos newsletter? | Uma vez por semana, às terças-feiras. |
| 7 | brand_voice | Qual é o tom de voz da marca nas redes? | Tom profissional, amigável e direto, evitando gírias pesadas. |
| 8 | brand_voice_partial_hallucination | Qual é o tom de voz da marca nas redes? | Tom profissional, amigável e direto, evitando gírias pesadas. |

*(As respostas candidatas e os chunks estão no JSON; o “task” da avaliação só expõe a candidata ao relatório.)*

### Relatório de métricas (execução local)

Execução: `uv run python -m app.application.agent.evals.run_rag_eval` (juiz `gpt-4o-mini`, abril/2026).

| Caso | Faithfulness | Answer relevance |
|------|----------------:|------------------:|
| jul_discount_grounded | 1.00 | 1.00 |
| jul_discount_hallucination | 0.00 | 0.00 |
| trial_length_grounded | 1.00 | 1.00 |
| trial_length_wrong | 0.00 | 0.30 |
| newsletter_frequency | 1.00 | 1.00 |
| newsletter_off_topic | 0.00 | 0.00 |
| brand_voice | 1.00 | 1.00 |
| brand_voice_partial_hallucination | 0.00 | 0.30 |
| **Médias** | **0.50** | **0.575** |

### Análise de falhas

- **jul_discount_hallucination** — Faithfulness e relevância zeradas: a candidata inventa 50% e brinde inexistentes; o juiz penaliza de forma consistente com o chunk (10%).
- **trial_length_wrong** — Faithfulness 0: afirma 30 dias contra política de 14 dias. Relevância 0.30: ainda fala em “trial”, mas o valor errado quebra o alinhamento com a resposta esperada.
- **newsletter_off_topic** — Resposta sobre SEO em vez de frequência da newsletter: irrelevante para a pergunta e sem suporte nos chunks sobre cadência.
- **brand_voice_partial_hallucination** — Tom e SLAs inventados (informalidade extrema, 5 min) contradizem as diretrizes recuperadas; relevância residual (0.30) por tocar no tema “tom” de forma incorreta.

Os casos **grounded** (1.00 / 1.00) validam que o pipeline de avaliação distingue respostas alinhadas a políticas fictícias de marketing usadas só para o benchmark.

Para reproduzir os números no seu ambiente, rode o comando de avaliação acima; pequenas variações são possíveis com juiz LLM.
