from abc import ABC, abstractmethod
from app.domain.models.history.history import History

class MemoryRepository(ABC):
    @abstractmethod
    async def get_memory(self, session_id: str) -> History:
        pass

    @abstractmethod
    async def save_memory(self, session_id: str, memory: History) -> None:
        pass