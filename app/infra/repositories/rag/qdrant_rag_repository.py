from __future__ import annotations

import base64
import hashlib
from io import BytesIO
from typing import Iterable

from openai import AsyncOpenAI
from pypdf import PdfReader
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qdrant_models

from app.domain.repositories.rag.rag_repository import RagRepository
from app.infra.config.env import settings

class QdrantRagRepository(RagRepository):
    def __init__(
        self,
        *,
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        seed_documents: list[str] | None = None,
    ) -> None:
        self._qdrant = AsyncQdrantClient(
            url=qdrant_url or settings.qdrant_url,
            api_key=qdrant_api_key if qdrant_api_key is not None else settings.qdrant_api_key,
            check_compatibility=False,
        )
        self._openai = AsyncOpenAI(api_key=settings.openai_api_key)
        self._collection_name = collection_name or settings.qdrant_collection_name
        self._embedding_model = embedding_model or settings.openai_embedding_model
        self._top_k = top_k or settings.rag_top_k
        self._score_threshold = (
            settings.rag_score_threshold if score_threshold is None else score_threshold
        )
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._seed_documents = seed_documents or []
        self._seeded = False

    async def retrieve_context(self, query: str) -> list[str]:
        await self._ensure_seeded() # Ingestão inicial de documentos para o RAG.
        query_vector = await self._embed_query(query) # Embed query para o banco vetorial.
        await self._ensure_collection(vector_size=len(query_vector)) # Verifica se a coleção existe e cria se não existir.
        results = await self._qdrant.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=self._top_k,
            score_threshold=self._score_threshold,
            with_payload=True,
        )
        snippets: list[str] = []
        for point in results.points:
            payload = point.payload or {}
            text = payload.get("text")
            if isinstance(text, str):
                snippets.append(text)
        return snippets

    async def add_content(self, content: str, content_type: str = "text") -> int:
        await self._ensure_seeded()
        extracted = self._extract_content_text(content, content_type)
        chunks = self._chunk_text(extracted)
        if not chunks:
            return 0
        vectors = await self._embed_texts(chunks)
        await self._ensure_collection(vector_size=len(vectors[0]))
        await self._upsert_chunks(chunks, vectors)
        return len(chunks)

    async def _ensure_seeded(self) -> None:
        if self._seeded:
            return
        chunks = self._chunk_documents(self._seed_documents)
        if not chunks:
            self._seeded = True
            return
        vectors = await self._embed_texts(chunks)
        await self._ensure_collection(vector_size=len(vectors[0]))
        await self._upsert_chunks(chunks, vectors)
        self._seeded = True

    async def _upsert_chunks(self, chunks: list[str], vectors: list[list[float]]) -> None:
        points = [
            qdrant_models.PointStruct(
                id=self._stable_chunk_id(chunk),
                vector=vector,
                payload={"text": chunk},
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        await self._qdrant.upsert(collection_name=self._collection_name, points=points)

    async def _ensure_collection(self, vector_size: int) -> None:
        exists = await self._qdrant.collection_exists(self._collection_name)
        if exists:
            return
        await self._qdrant.create_collection(
            collection_name=self._collection_name,
            vectors_config=qdrant_models.VectorParams(
                size=vector_size,
                distance=qdrant_models.Distance.COSINE,
            ),
        )

    async def _embed_query(self, query: str) -> list[float]:
        response = await self._openai.embeddings.create(
            model=self._embedding_model,
            input=query,
        )
        return response.data[0].embedding

    async def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = await self._openai.embeddings.create(
            model=self._embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def _chunk_documents(self, documents: Iterable[str]) -> list[str]:
        chunks: list[str] = []
        for document in documents:
            for chunk in self._chunk_text(document):
                if chunk:
                    chunks.append(chunk)
        return chunks

    def _extract_content_text(self, content: str, content_type: str) -> str:
        if content_type == "text":
            return content
        if content_type == "pdf_base64":
            return self._extract_pdf_text(content)
        raise ValueError("content_type must be 'text' or 'pdf_base64'")

    def _extract_pdf_text(self, base64_payload: str) -> str:
        raw = base64.b64decode(base64_payload)
        reader = PdfReader(BytesIO(raw))
        pages: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text:
                pages.append(page_text)
        return "\n".join(pages)

    def _chunk_text(self, text: str) -> list[str]:
        normalized = " ".join(text.split())
        if len(normalized) <= self._chunk_size:
            return [normalized] if normalized else []

        chunks: list[str] = []
        step = max(1, self._chunk_size - self._chunk_overlap)
        for start in range(0, len(normalized), step):
            end = start + self._chunk_size
            piece = normalized[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(normalized):
                break
        return chunks

    @staticmethod
    def _stable_chunk_id(chunk: str) -> int:
        # Qdrant accepts unsigned integer ids; keep deterministic ids for idempotent upserts.
        digest = hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:16]
        return int(digest, 16)
