## Parte 1 — Desafio de Código (Escolha 1 de 2)

### Opção A — Pipeline RAG com Avaliação

**Contexto:** Você precisa construir um pipeline RAG mínimo viável e uma suite de avaliação automatizada.

**Requisitos:**

1. **Ingestão:** implemente um script que aceite um conjunto de documentos (PDF ou texto plano), faça chunking, gere embeddings e armazene em um vector store de sua escolha (ex: Chroma, Qdrant, pgvector).
2. **Retrieval + Generation:** implemente um endpoint HTTP (`POST /query`) que:
   - Receba uma pergunta em linguagem natural.
   - Recupere os `k` chunks mais relevantes.
   - Monte o prompt e chame um LLM (pode usar qualquer provider — OpenAI, Anthropic, Ollama local, etc.).
   - Retorne a resposta com as fontes utilizadas.
3. **Avaliação:** implemente ao menos **duas métricas** de avaliação sobre um conjunto de pares (pergunta, resposta esperada):
   - Faithfulness (a resposta está suportada pelos chunks recuperados?)
   - Answer Relevance (a resposta responde à pergunta?)
   - Pode usar RAGAS, LLM-as-judge, ou implementação própria — justifique a escolha.
4. **Observabilidade:** adicione tracing mínimo (ex: log estruturado ou OpenTelemetry) registrando: latência total, tokens consumidos, chunks recuperados.

**Entregáveis:**
- Código-fonte com instruções de execução.
- 5–10 pares (pergunta / resposta esperada) usados na avaliação.
- Relatório curto (no README) com os resultados das métricas e análise de falhas.

---

# API do agente (`1_agent_api`)

API em FastAPI para um agente de marketing com `pydantic-ai`, memória local e RAG com Qdrant.

A API usa DDD como principio, então as camadas de applicação, dominio e infraestrutura são bem desacopladas.

Isso possibilita rodar o serviço usando Qdrant como vectorDB e facilmente trocar para outro técnologia, apenas implementando o repositório de dominio.

Escolhi utilizar `pydantic-ai` pela facilidade e velocidade, junto de pydantic-eval, para avaliação do agente desenvolvido.

Você pode rodar tests unitarios e de integração com `make test`.

## Como o agente funciona

O agente é um grafo simples, com uma etapa de recuperação de contexto no Qdrant e outra etapa de geração de resposta com o modelo.

A cada pergunta, ele busca os trechos mais relevantes na base vetorial, monta o contexto e envia isso junto da mensagem do usuário para o agente.

Também existe memória local por sessão, então o histórico da conversa pode ser reaproveitado nas próximas interações.

## Como utilizar a API

Depois de subir a aplicação, o FastAPI já expõe a documentação interativa por padrão em `http://localhost:8000/docs`. Nela você pode ver os contratos, testar os endpoints e inspecionar os schemas de request e response.

O fluxo de uso da API é simples:

1. Primeiro, envie conteúdo para o endpoint de ingestão do RAG, para alimentar a base vetorial com textos ou documentos que o agente poderá consultar.
2. Depois, use o endpoint de conversa para enviar a mensagem do usuário.
3. Se quiser manter contexto entre chamadas, envie o mesmo `session_id`. Se não enviar, a API gera um `session_id` automaticamente.

Os endpoints principais são:

- `POST /agents/rag` — adiciona conteúdo ao RAG e retorna quantos *chunks* foram gerados.
- `POST /agents/` — envia uma mensagem para o agente e retorna a resposta, o `session_id` usado e os trechos recuperados no RAG.
- `POST /agents/query` — faz a mesma coisa que `POST /agents/`; mantive esse endpoint como alternativa.

Na prática, o fluxo esperado é: carregar conteúdo via `/agents/rag` e depois conversar com o agente via `/agents/`.

## Escolha do pyPDF
Para este desafio, escolhi `pyPDF` porque ele resolve bem o caso básico de extração de texto com um setup pequeno e rápido de colocar para rodar.

Em um ambiente de produção, eu provavelmente avaliaria uma alternativa como `docling`, principalmente se houvesse necessidade de lidar melhor com PDFs mais complexos, tabelas, layouts irregulares ou pipelines de ingestão mais robustos.

Aqui, como o objetivo era manter a solução enxuta e funcional, preferi a opção mais simples.

## Requisitos

- Python 3.13 ou superior
- [uv](https://docs.astral.sh/uv/) (recomendado) ou pip
- Arquivo `.env` na raiz deste pacote (ver `app/infra/config/env.py`). A variável `OPENAI_API_KEY` é obrigatória para embeddings, chat e avaliação com juiz LLM.

## Como executar a API

Partindo da raiz do repositório `assessment`:

```bash
cd 1_agent_api
uv sync
uv run fastapi dev main.py
```

Outros comandos úteis, como subir o Qdrant, rodar migrações e executar a avaliação, estão no `Makefile` da raiz do `assessment`.

## Avaliação RAG (`pydantic_evals`)

A avaliação usa duas métricas principais, ambas calculadas por um juiz LLM com resposta em formato estruturado:

1. **Faithfulness** — mede se a resposta candidata está de acordo com os *chunks* recuperados, sem inventar fatos fora deles.
2. **Answer relevance** — mede se a resposta realmente responde à pergunta; a resposta esperada no *dataset* serve como referência, sem exigir que o texto seja igual.

Os casos de avaliação, com pergunta, resposta esperada, resposta candidata e *chunks*, estão em:

`app/application/agent/evals/data/rag_eval_pairs.json`

### Como executar as avaliações

Na raiz do `assessment`:

```bash
make eval
```

Ou, dentro de `1_agent_api`:

```bash
cd 1_agent_api
uv sync
# Avaliação completa (chama a API do juiz LLM)
uv run python -m app.application.agent.evals.run_rag_eval

# Teste rápido, sem chamar a API (scores fixos de stub)
uv run python -m app.application.agent.evals.run_rag_eval --stub

# Execução com outro arquivo de casos
uv run python -m app.application.agent.evals.run_rag_eval --pairs caminho/para/casos.json
```

Se aparecer um aviso dizendo que `VIRTUAL_ENV` aponta para outro projeto, como o `.venv` do `mkt-fe`, ative o ambiente do próprio `assessment`/`1_agent_api` ou execute os comandos sem outro *venv* ativo no shell, para que o `uv` use o ambiente correto.

Para rodar os testes dos avaliadores, nos quais o juiz pode ser substituído:

```bash
cd 1_agent_api
uv run python -m pytest app/application/agent/evals/ -q
```

### Casos do *dataset* (pergunta -> resposta esperada)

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

As respostas candidatas e os *chunks* vêm do JSON. Durante a avaliação, a *task* retorna apenas a resposta candidata; as notas são geradas pelos avaliadores.

### Relatório de métricas (execução local)

Os números abaixo vieram de uma execução local em abril de 2026, usando `make eval` na raiz do `assessment` ou `uv run python -m app.application.agent.evals.run_rag_eval` dentro de `1_agent_api`, com juiz em `gpt-4o-mini`. Como há um juiz LLM no processo, pequenas variações entre execuções são esperadas.

| Caso | Faithfulness | Answer relevance |
|------|-------------:|-----------------:|
| jul_discount_grounded | 1,00 | 1,00 |
| jul_discount_hallucination | 0,00 | 0,00 |
| trial_length_grounded | 1,00 | 1,00 |
| trial_length_wrong | 0,00 | 0,00 |
| newsletter_frequency | 1,00 | 1,00 |
| newsletter_off_topic | 0,00 | 0,00 |
| brand_voice | 1,00 | 1,00 |
| brand_voice_partial_hallucination | 0,00 | 0,30 |
| Médias | 0,50 | 0,537 |

### Análise resumida das falhas

- **jul_discount_hallucination** — As notas ficaram zeradas porque a resposta candidata fala em 50% de desconto e em um brinde que não aparecem nos *chunks* recuperados, que mencionam apenas 10%. O juiz identifica tanto o erro nos fatos quanto o erro em relação à pergunta.
- **trial_length_wrong** — Faithfulness e relevância ficaram em zero porque a resposta fala em 30 dias, enquanto o material de apoio informa 14 dias. Para o juiz, isso não é sustentado pelos trechos nem responde corretamente ao que foi perguntado.
- **newsletter_off_topic** — A resposta candidata fala sobre SEO em vez da frequência da newsletter. Ou seja, não responde à pergunta e também não se apoia nos trechos relevantes.
- **brand_voice_partial_hallucination** — A nota de faithfulness vai para zero porque a resposta contradiz o tom descrito nos trechos, com informalidade excessiva e prazos inventados. A relevância fica em 0,30 porque a resposta ainda toca no tema de tom de voz, mas de forma incompatível com o esperado.

Os casos com nota 1,00 / 1,00 mostram que o *pipeline* consegue distinguir respostas alinhadas ao material de marketing usado neste *benchmark*.

Para reproduzir os resultados, rode novamente `make eval` ou o módulo `run_rag_eval`. Se quiser comparar execuções, use sempre o mesmo modelo de juiz e as mesmas condições de teste.

### Possíveis ajustes

- **Consistência do juiz** — vale fixar melhor o modelo e os parâmetros, como temperatura baixa ou zero, além de documentar a versão exata. Isso reduz a variação das médias entre execuções.
- **Critérios mais claros** — o *prompt* do juiz pode explicar melhor o que conta como “relevante” em casos mais ambíguos, por exemplo quando a resposta acerta o assunto, mas erra um número.
- **Métricas híbridas** — em casos objetivos, como números, datas e percentuais, faz sentido complementar o juiz com checagens determinísticas e deixar o LLM para avaliar tom, sentido da resposta e paráfrase.
- **RAG de produção** — melhorias na recuperação, como *rerank*, mais *chunks* ou *query expansion*, tendem a aumentar a faithfulness antes mesmo de qualquer ajuste na avaliação.
- **CI** — uma abordagem prática é rodar `run_rag_eval --stub` no fluxo rápido e deixar a avaliação completa com API para *merge* em `main` ou para rodadas agendadas, equilibrando custo e cobertura.
