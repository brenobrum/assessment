from abc import ABC, abstractmethod


class RagRepository(ABC):
    @abstractmethod
    async def retrieve_context(self, query: str) -> list[str]:
        """Return contextual snippets relevant to the user query."""
        pass
