import asyncio
from app.application.agent.usecases.chat_usecase import ChatUsecase


def test_chat_delegates_to_marketing_agent_and_returns_reply(monkeypatch):
    expected_message = "Create a launch campaign"
    expected_session_id = "session-123"
    expected_reply = "Here is your campaign strategy."

    created_agents = []

    class FakeMarketingAgent:
        def __init__(self, memory_repository):
            self.memory_repository = memory_repository
            self.run_calls = []
            created_agents.append(self)

        async def run(self, message, session_id):
            self.run_calls.append((message, session_id))
            return expected_reply

    class FakeLocalMemoryRepository:
        pass

    monkeypatch.setattr(
        "app.application.agent.usecases.chat_usecase.LocalMemoryRepository",
        FakeLocalMemoryRepository,
    )
    monkeypatch.setattr(
        "app.application.agent.usecases.chat_usecase.MarketingAgent",
        FakeMarketingAgent,
    )

    usecase = ChatUsecase()

    reply = asyncio.run(usecase.chat(expected_message, session_id=expected_session_id))

    assert reply == expected_reply
    assert isinstance(usecase._memory_repository, FakeLocalMemoryRepository)
    assert created_agents[0].memory_repository is usecase._memory_repository
    assert created_agents[0].run_calls == [(expected_message, expected_session_id)]
