from app.infra.repositories.agent.pydantic_ai.marketing_agent import MarketingAgent
from app.infra.repositories.memory.local.local_memory_repository import LocalMemoryRepository


class ChatUsecase:
    def __init__(self) -> None:
        self._memory_repository = LocalMemoryRepository()
        self._marketing_agent = MarketingAgent(memory_repository=self._memory_repository)

    async def chat(self, message: str, session_id: str) -> str:
        return await self._marketing_agent.run(message, session_id=session_id)
