import asyncio

from pydantic_ai.messages import ModelRequest

from app.domain.models.history.history import History
from app.infra.repositories.agent.pydantic_ai.marketing_agent import MarketingAgent
from app.infra.repositories.memory.local.local_memory_repository import LocalMemoryRepository, MEMORY


class _FakeAgentRunResult:
    def __init__(self, output: str, messages):
        self.output = output
        self._messages = list(messages)

    def all_messages(self):
        return list(self._messages)


class _FakeLlmAgent:
    def __init__(self):
        self.calls = []

    async def run(self, user_message: str, *, message_history=None):
        history = list(message_history or [])
        self.calls.append((user_message, history))
        updated = history + [ModelRequest.user_text_prompt(user_message)]
        return _FakeAgentRunResult(f"reply:{user_message}", updated)


def test_marketing_agent_persists_and_reuses_message_history():
    MEMORY.clear()
    fake_llm = _FakeLlmAgent()
    memory = LocalMemoryRepository()
    agent = MarketingAgent(memory_repository=memory, llm=fake_llm)

    first = asyncio.run(agent.run("hello", session_id="s1"))
    second = asyncio.run(agent.run("follow up", session_id="s1"))

    assert first == "reply:hello"
    assert second == "reply:follow up"
    assert len(fake_llm.calls) == 2
    assert fake_llm.calls[0][1] == []
    assert len(fake_llm.calls[1][1]) == 1

    stored = asyncio.run(memory.get_memory("s1"))
    assert isinstance(stored, History)
    assert len(stored.message_history) == 2


def test_local_memory_repository_isolated_by_session():
    MEMORY.clear()
    memory = LocalMemoryRepository()

    first = asyncio.run(memory.get_memory("a"))
    second = asyncio.run(memory.get_memory("b"))

    assert first.session_id == "a"
    assert second.session_id == "b"
    assert first is not second
