from app.domain.repositories.memory.memory_repository import MemoryRepository
from app.domain.models.history.history import History


MEMORY: dict[str, History] = {}


class LocalMemoryRepository(MemoryRepository):
    async def get_memory(self, session_id: str) -> History:
        existing = MEMORY.get(session_id)
        if existing is not None:
            return existing
        empty = History(session_id=session_id, message_history=[])
        MEMORY[session_id] = empty
        return empty

    async def save_memory(self, session_id: str, memory: History) -> None:
        MEMORY[session_id] = memory.model_copy(deep=True)
