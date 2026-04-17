from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelRequest
from uuid import UUID

from app.application.agent import agent_routes
from app.infra.repositories.memory.local.local_memory_repository import MEMORY
from main import app


class _FakeRunResult:
    def __init__(self, output: str, messages):
        self.output = output
        self._messages = list(messages)

    def all_messages(self):
        return list(self._messages)


class _FakeLlm:
    async def run(self, user_message: str, *, message_history=None):
        history = list(message_history or [])
        updated_history = history + [ModelRequest.user_text_prompt(user_message)]
        reply = f"reply:{user_message}:history={len(history)}"
        return _FakeRunResult(reply, updated_history)


def test_post_agents_persists_session_history_between_requests():
    MEMORY.clear()
    fake_llm = _FakeLlm()
    original_llm = agent_routes._chat_usecase._marketing_agent._llm
    agent_routes._chat_usecase._marketing_agent._llm = fake_llm

    try:
        client = TestClient(app)
        first = client.post("/agents/", json={"message": "first", "session_id": "s1"})
        second = client.post("/agents/", json={"message": "second", "session_id": "s1"})
    finally:
        agent_routes._chat_usecase._marketing_agent._llm = original_llm

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == {"message": "reply:first:history=0", "session_id": "s1"}
    assert second.json() == {"message": "reply:second:history=1", "session_id": "s1"}
    assert len(MEMORY["s1"].message_history) == 2


def test_post_agents_generates_session_id_when_missing():
    MEMORY.clear()
    fake_llm = _FakeLlm()
    original_llm = agent_routes._chat_usecase._marketing_agent._llm
    agent_routes._chat_usecase._marketing_agent._llm = fake_llm
    client = TestClient(app)

    try:
        response = client.post("/agents/", json={"message": "missing session"})
    finally:
        agent_routes._chat_usecase._marketing_agent._llm = original_llm

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "reply:missing session:history=0"
    assert isinstance(body["session_id"], str)
    assert body["session_id"]
    UUID(body["session_id"])
