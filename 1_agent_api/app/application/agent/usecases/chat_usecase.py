from app.infra.repositories.agent.pydantic_ai.marketing_agent import MarketingAgent
from app.infra.repositories.memory.local.local_memory_repository import LocalMemoryRepository
from app.infra.repositories.rag.qdrant_rag_repository import QdrantRagRepository
from app.domain.repositories.rag.rag_repository import RagRepository


class ChatUsecase:
    def __init__(self) -> None:
        self._memory_repository = LocalMemoryRepository()
        self._rag_repository: RagRepository = QdrantRagRepository()
        self._marketing_agent = MarketingAgent(
            memory_repository=self._memory_repository,
            rag_repository=self._rag_repository,
        )

    async def chat(self, message: str, session_id: str) -> tuple[str, list[str]]:
        return await self._marketing_agent.run(message, session_id=session_id)

    async def add_to_rag(self, content: str, content_type: str = "text") -> int:
        return await self._rag_repository.add_content(content=content, content_type=content_type)
