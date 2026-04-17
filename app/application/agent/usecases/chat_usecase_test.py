import asyncio
from app.application.agent.usecases.chat_usecase import ChatUsecase


def test_chat_delegates_to_marketing_agent_and_returns_reply(monkeypatch):
    expected_message = "Create a launch campaign"
    expected_session_id = "session-123"
    expected_reply = "Here is your campaign strategy."
    expected_rag = ["rag snippet A", "rag snippet B"]

    created_agents = []

    class FakeMarketingAgent:
        def __init__(self, memory_repository, rag_repository):
            self.memory_repository = memory_repository
            self.rag_repository = rag_repository
            self.run_calls = []
            created_agents.append(self)

        async def run(self, message, session_id):
            self.run_calls.append((message, session_id))
            return expected_reply, expected_rag

    class FakeLocalMemoryRepository:
        pass

    class FakeQdrantRagRepository:
        pass

    monkeypatch.setattr(
        "app.application.agent.usecases.chat_usecase.LocalMemoryRepository",
        FakeLocalMemoryRepository,
    )
    monkeypatch.setattr(
        "app.application.agent.usecases.chat_usecase.MarketingAgent",
        FakeMarketingAgent,
    )
    monkeypatch.setattr(
        "app.application.agent.usecases.chat_usecase.QdrantRagRepository",
        FakeQdrantRagRepository,
    )

    usecase = ChatUsecase()

    reply = asyncio.run(usecase.chat(expected_message, session_id=expected_session_id))

    assert reply == (expected_reply, expected_rag)
    assert isinstance(usecase._memory_repository, FakeLocalMemoryRepository)
    assert isinstance(usecase._rag_repository, FakeQdrantRagRepository)
    assert created_agents[0].memory_repository is usecase._memory_repository
    assert created_agents[0].rag_repository is usecase._rag_repository
    assert created_agents[0].run_calls == [(expected_message, expected_session_id)]


def test_add_to_rag_delegates_to_rag_repository(monkeypatch):
    class FakeMarketingAgent:
        def __init__(self, memory_repository, rag_repository):
            self.memory_repository = memory_repository
            self.rag_repository = rag_repository

        async def run(self, message, session_id):
            return "unused", []

    class FakeLocalMemoryRepository:
        pass

    class FakeQdrantRagRepository:
        def __init__(self):
            self.calls = []

        async def add_content(self, content: str, content_type: str = "text") -> int:
            self.calls.append((content, content_type))
            return 3

        async def retrieve_context(self, query: str) -> list[str]:
            return []

    monkeypatch.setattr(
        "app.application.agent.usecases.chat_usecase.LocalMemoryRepository",
        FakeLocalMemoryRepository,
    )
    monkeypatch.setattr(
        "app.application.agent.usecases.chat_usecase.MarketingAgent",
        FakeMarketingAgent,
    )
    monkeypatch.setattr(
        "app.application.agent.usecases.chat_usecase.QdrantRagRepository",
        FakeQdrantRagRepository,
    )

    usecase = ChatUsecase()
    chunks_added = asyncio.run(usecase.add_to_rag("doc text", content_type="text"))

    assert chunks_added == 3
    assert isinstance(usecase._rag_repository, FakeQdrantRagRepository)
    assert usecase._rag_repository.calls == [("doc text", "text")]
