from abc import ABC, abstractmethod


class RagRepository(ABC):
    @abstractmethod
    async def add_content(self, content: str, content_type: str = "text") -> int:
        """Ingest content into the RAG store and return number of chunks added."""
        pass

    @abstractmethod
    async def retrieve_context(self, query: str) -> list[str]:
        """Return contextual snippets relevant to the user query."""
        pass
