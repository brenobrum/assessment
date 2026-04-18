
## Desafio - 3
Você foi contratado para construir um **assistente de suporte ao cliente** baseado em LLM para uma empresa de e-commerce. O assistente deve:

- Responder perguntas sobre pedidos, produtos e políticas da loja.
- Escalar para um atendente humano quando necessário.
- Manter contexto de múltiplas interações do mesmo usuário.
- Processar ~500 conversas simultâneas com latência P95 < 3s.

**Entregável:** um diagrama de arquitetura (pode ser ASCII, Mermaid, draw.io exportado como imagem ou link) + descrição dos componentes principais respondendo:

1. Como o contexto do usuário é gerenciado entre sessões?
2. Onde o RAG se encaixa e quais dados ele indexa?
3. Como você detecta e roteia para escalação humana?
4. Quais são os gargalos de latência e como você os mitiga?
5. Como você monitora qualidade das respostas em produção?

---

## Funcionamento

### Cliente e API
O usuário interage pelo frontend, seja web ou aplicativo móvel. Cada mensagem segue para a API REST, normalmente em um endpoint como `POST /chat`, que autentica a requisição, resolve o `session_id` e encaminha o processamento para o serviço principal.

### Sessão, persistência e cache
Cada sessão de chat é persistida na base de dados, por exemplo PostgreSQL, com histórico completo, metadados e referências úteis ao negócio, como `order_id`.

Para reduzir a latência na montagem do contexto enviado ao modelo, as últimas N mensagens, ou um resumo curto da conversa, podem ficar em Redis com TTL. A estrutura usada pode variar conforme a necessidade, como `SET`, lista ordenada ou hash por sessão. O importante é que Redis funcione como cache de leitura, enquanto a base relacional continua sendo a fonte de verdade para auditoria e recuperação em caso de cache miss.

### Modo de atendimento
A sessão pode carregar um atributo de modo que indica se aquele usuário está sendo atendido pelo agente de IA ou por um atendente humano. Esse modo define para qual fluxo a mensagem será encaminhada depois do `/chat`.

### Agente de IA com pydantic-ai
O núcleo da solução é um agente em grafo construído com pydantic-ai. Esse agente reúne três blocos principais:

1. Instruções de sistema, como identidade da marca, tom de voz, limites de conteúdo e políticas de privacidade.
2. Contexto de negócio, como tipo de cliente, escopo do assistente e regras operacionais da empresa.
3. Ferramentas (`tools`) que o modelo pode chamar de forma tipada e testável.

### RAG
Quando a pergunta exige informação factual que o modelo não deveria inventar, o agente aciona o RAG. Nessa etapa, ele consulta uma base vetorial com documentos da loja, como catálogo, preços, fichas de produto, FAQs e procedimentos internos.

Exemplo: se o usuário perguntar “qual é o preço do produto X?”, a resposta precisa ser ancorada nos trechos recuperados, e não em memória implícita do modelo.

### Escalação para humano
A decisão de transferir a conversa para um humano, seja por frustração explícita, pedido do cliente ou regra de risco, aparece como um nó claro dentro do grafo do agente. Uma tool dedicada materializa esse handoff, seja criando ticket, publicando em fila ou alterando o modo da sessão para atendimento humano, sempre com rastreabilidade.

### Qualidade e pipeline de entrega
A qualidade das respostas precisa ser tratada antes e depois da entrada em produção. Isso inclui CI/CD com gates de teste, revisão de prompts, avaliações automáticas com LLM-as-judge ou checklists em conjuntos de casos, além de testes unitários e de integração sobre o grafo e sobre as saídas das ferramentas.

O objetivo é evitar regressões quando o conhecimento indexado muda, quando novas regras entram em vigor ou quando o comportamento do assistente é ajustado.

### Como escalar para ~500 usuários com P95 abaixo de 3 segundos
Serviços desacoplados ajudam bastante. Chat, indexação do RAG e integrações com CRM podem escalar separadamente e falhar de forma isolada, sem travar o restante do sistema. Na borda, API Gateway e load balancer distribuem tráfego, encerram TLS, aplicam rate limiting e fazem o roteamento para múltiplas réplicas do serviço de chat.

Outro ponto importante é manter o estado fora do processo. As instâncias do chat devem ser o mais stateless possível, deixando sessão e janela recente em Redis e histórico durável em Postgres. Isso permite adicionar réplicas sem depender de memória local presa a um único container.

Mesmo que a resposta possa não ser retornada antes de 3 segundos, streaming no chat pode fazer a sensação da resposta ser mais rapida, diminuindo o o tempo percebido de resposta.

No lado de dados, vale usar connection pools para Postgres e Redis, read replicas no SQL quando o volume de leitura aumentar, e uma base vetorial dimensionada para o QPS de retrieve. A indexação e o reprocessamento de documentos do RAG devem rodar em filas assíncronas, fora do caminho síncrono do `POST /chat`.

No request síncrono, algumas otimizações fazem diferença: `top_k` baixo, score threshold, embedding cache para perguntas repetidas. Também ajuda manter a mesma region do endpoint do modelo, configurar timeouts, retries com exponential backoff e circuit breaker para lidar com instabilidade do fornecedor.

Por fim, a operação precisa de métricas por etapa, autoscaling por CPU, memória ou profundidade de fila, e load testing antes de períodos críticos, como campanhas ou sazonalidades fortes.

---

## Diagramas

O primeiro diagrama mostra só a stack e com quem cada camada fala (sem detalhe do grafo do agente). Os seguintes aprofundam o interior do agente (nós, RAG e escalação).

### 1. Stack do sistema e comunicação

Visão de implantação: cliente, entrada HTTP, serviço de aplicação, dados, modelo externo, humano e observabilidade.

```mermaid
flowchart TB
    subgraph client["Cliente"]
        FE[Frontend web ou mobile]
    end

    subgraph edge["Entrada"]
        GW[API Gateway ou LB + TLS]
    end

    subgraph app["Aplicação"]
        SVC[Serviço de chat / orquestração]
    end

    subgraph data["Dados e conhecimento"]
        REDIS[(Redis cache sessão + TTL)]
        PG[(Postgres histórico e metadados)]
        VDB[(Vector DB RAG)]
    end

    subgraph external["Externos"]
        LLM[API do fornecedor LLM]
        CRM[CRM ou fila de atendentes]
    end

    subgraph obs["Observabilidade"]
        OTE[Logs traces métricas]
    end

    FE -->|HTTPS| GW
    GW -->|REST ex POST chat| SVC
    SVC <-->|ler escrever cache| REDIS
    SVC <-->|persistência| PG
    SVC <-->|retrieve| VDB
    SVC <-->|tokens| LLM
    SVC <-->|handoff estado| CRM
    OTE -.->|telemetria| SVC
    OTE -.->|opcional| GW
```

Leitura: o serviço de chat é a caixa principal de runtime no diagrama de sistema. O pydantic-ai roda dentro desse serviço. Redis, Postgres, vector DB e API do LLM são dependências com as quais esse serviço conversa diretamente.

---

### 2. Interior do agente, grafo de alto nível

Aqui a ideia é mostrar o fluxo lógico entre os nós do agente, sem repetir Redis e Postgres.

```mermaid
flowchart TB
    START([Início do turno]) --> LOAD[Carregar contexto e políticas]
    LOAD --> RAGN[Nó RAG retrieve]
    RAGN --> GEN[Nó geração LLM]
    GEN --> ESC[Nó decisão escalação]
    ESC -->|continuar| OUT([Resposta ao cliente])
    ESC -->|escalar| HAND[Tool handoff humano]
    HAND --> OUTCRM([Atualizar sessão e CRM])
```

---

### 3. Interior do agente, detalhe do nó RAG

Este diagrama detalha o que acontece dentro do passo de recuperação de contexto.

```mermaid
flowchart LR
    Q[Query do utilizador + contexto curto] --> EMB[Embedding da query]
    EMB --> SEARCH[Busca vetorial top_k]
    SEARCH --> VDB[(Vector DB)]
    VDB --> CHUNKS[Chunks e scores]
    CHUNKS --> BUILD[Montar bloco de contexto no prompt]
    BUILD --> NEXT[Devolver ao nó de geração]
```

---

### 4. Interior do agente, nó de escalação e tool

Aqui está a decomposição da decisão entre continuar no automático ou encaminhar para um humano.

```mermaid
flowchart TB
    subgraph signals["Entradas do nó"]
        INT[Intenção e confiança NLU]
        TRG[Palavras-gatilho e pedido explicito]
        RAGS[Qualidade do retrieve score]
    end

    INT --> DEC{Escalar?}
    TRG --> DEC
    RAGS --> DEC

    DEC -->|sim| TTOOL[Executar tool rotear humano]
    TTOOL --> FILA[Publicar na fila ou CRM]
    DEC -->|não| OK[Seguir para resposta do modelo]
```

---

### 5. Qualidade e CI/CD em relação ao código do agente

Este último mostra a ligação entre repositório, pipeline e serviço em produção.

```mermaid
flowchart LR
    subgraph pipeline["Pipeline"]
        GIT[Repositório]
        CI[CI testes estáticos]
        EVAL[Evals LLM-as-judge datasets]
        CD[Deploy]
    end

    GIT --> CI
    CI --> EVAL
    EVAL --> CD
    CD -.->|nova versão| SVC[Serviço de chat em produção]
```

(O serviço `SVC` é o mesmo conceito do diagrama 1; aqui aparece apenas a ligação com o ciclo de entrega.)
