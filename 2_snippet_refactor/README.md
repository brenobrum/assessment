## Desafio - 2

O trecho abaixo implementa uma busca por similaridade em um sistema RAG. Revise criticamente e liste **todos os problemas** que você identificar — bugs, riscos de produção, má prática, performance, segurança ou design.

```python
import openai
import numpy as np

client = openai.OpenAI(api_key="sk-prod-xxxxxxxxxxxxxxxxxxx")

def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=text
    )
    return response.data[0].embedding

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search(query, documents):
    query_emb = get_embedding(query)
    results = []
    for doc in documents:
        doc_emb = get_embedding(doc["content"])
        score = cosine_similarity(query_emb, doc_emb)
        results.append({"doc": doc, "score": score})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:3]
```

Após listar os problemas, reescreva o trecho corrigindo os pontos críticos.

---

# Problemas encontrados
Os seguinte codigo será julgado como um código em produção, e não apenas um code snippet.

```python
def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-ada-002",
        input=text
    )
    return response.data[0].embedding

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search(query, documents):
    query_emb = get_embedding(query)
    results = []
    for doc in documents:
        doc_emb = get_embedding(doc["content"])
        score = cosine_similarity(query_emb, doc_emb)
        results.append({"doc": doc, "score": score})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:3]
```

## Open api key de produção
Open AI key de produção usada como string hard coded, problema claro de segurança.

Utilizaria env variables para controlar dependendo do ambiente.

## Falta de error handling
Não existe nenhuma validação de erro no codigo, deveria haver para todas as chamadas de client e para os calculos.

principalmente em 

```python
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) # pode haver divisão por zero
```

## Falta de logging
Não existe um log durante o processo, sem vizibilidade da execução do código.

## Embeddings recalculados toda vez para todos os documentos
No trecho de código:

```python
    for doc in documents:
        doc_emb = get_embedding(doc["content"]) # chamado novamente para todos os resultados originais.
```

get embeddings acontece para todos os documentos, sempre.

## Ingestão manual de documentos
O correto seria utilizar um banco de dados vetorias.

## Falta de tipagem
Dificulta muito o entendimento do código, aumenta muito a change de erros.

Usaria pydantic e type hints

## Busca retorna todos os resultados, não existe treshold
```python
results.sort(key=lambda x: x["score"], reverse=True)
return results[:3]
```

Pode ser interessante ignorar alguns documentos, baseado no score obtido.