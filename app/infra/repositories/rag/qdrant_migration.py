from __future__ import annotations

import asyncio

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qdrant_models

from app.infra.config.env import settings


async def run_migration() -> None:
    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        check_compatibility=False,
    )
    exists = await qdrant.collection_exists(settings.qdrant_collection_name)
    if exists:
        print(f"Qdrant collection '{settings.qdrant_collection_name}' already exists.")
        return

    openai_client = AsyncOpenAI(api_key=settings.openai_api_key)
    probe = await openai_client.embeddings.create(
        model=settings.openai_embedding_model,
        input="qdrant migration probe",
    )
    vector_size = len(probe.data[0].embedding)

    await qdrant.create_collection(
        collection_name=settings.qdrant_collection_name,
        vectors_config=qdrant_models.VectorParams(
            size=vector_size,
            distance=qdrant_models.Distance.COSINE,
        ),
    )
    print(
        f"Created Qdrant collection '{settings.qdrant_collection_name}' "
        f"with vector size {vector_size}."
    )


if __name__ == "__main__":
    asyncio.run(run_migration())
