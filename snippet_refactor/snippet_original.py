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