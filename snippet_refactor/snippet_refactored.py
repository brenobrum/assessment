import os
import openai
import numpy as np
from typing import Any, Dict, List

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# logging
def error(message):
    print(f"Error: {message}")

def info(message):
    print(f"Info: {message}")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set")

client = openai.OpenAI(api_key=OPENAI_API_KEY)


## Adicionando logging e error handling para o embedding
def get_embedding(text) -> List[float] | None:
    try:
        response = client.embeddings.create(
            model="text-embedding-ada-002",
            input=text
        )
        info(f"Embedding for {text} created successfully")
        return response.data[0].embedding
    except Exception as e:
        error(f"Error getting embedding: {e}")
        return None


## Adicionando indexação de documentos, os embeddings serão calculados e armazenados localmente, esse seria o banco de dados vetorial em produção.
def index_documents(documents: List[Any]) -> List[List[float]]:
    embeddings: List[Any] = []
    for doc in documents:
        doc_emb: List[float] | None = get_embedding(doc["content"])
        if not doc_emb:
            error(f"Error getting embedding for {doc['content']}")
            continue
        embeddings.append(doc_emb)
    return embeddings


def cosine_similarity(a: List[float], b: List[float]) -> float:
    try:
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    except Exception as e:
        error(f"Error calculating cosine similarity: {e}")
        return 0

## Search agora é simplificado, não precisamos mais calcular o embedding para cada documento, apenas passamos o embedding do query e o embedding dos documentos.
def search(query: str, embeddings: List[List[float]]) -> List[Any]:
    try:
        query_emb: List[float] | None = get_embedding(query)
        if not query_emb:
            error(f"Error getting embedding for {query}")
            return []

        results: List[Any] = []
        for doc in embeddings:
            if not doc:
                error(f"Missing embedding for {query}")
                continue

            score: float = cosine_similarity(query_emb, doc)
            if score < 0.5: # Ignorar scores abaixo de 0.5, não é relevante para a busca. Seria interessante um fine tuning em produção.
                continue
            results.append({"doc": doc, "score": score})


        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:3]

    except Exception as e:
        error(f"Error searching: {e}")
        return []