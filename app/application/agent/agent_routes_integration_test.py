from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelRequest
from uuid import UUID

from app.application.agent import agent_routes
from app.domain.repositories.rag.rag_repository import RagRepository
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


class _FakeRagRepository(RagRepository):
    async def add_content(self, content: str, content_type: str = "text") -> int:
        if content_type == "text":
            return 2
        return 1

    async def retrieve_context(self, query: str) -> list[str]:
        return [f"ctx:{query}:1", f"ctx:{query}:2"]


def test_post_agents_persists_session_history_between_requests():
    MEMORY.clear()
    fake_llm = _FakeLlm()
    fake_rag = _FakeRagRepository()
    original_llm = agent_routes._chat_usecase._marketing_agent._llm
    original_rag_usecase = agent_routes._chat_usecase._rag_repository
    original_rag_agent = agent_routes._chat_usecase._marketing_agent._rag_repository
    agent_routes._chat_usecase._marketing_agent._llm = fake_llm
    agent_routes._chat_usecase._rag_repository = fake_rag
    agent_routes._chat_usecase._marketing_agent._rag_repository = fake_rag

    try:
        client = TestClient(app)
        first = client.post("/agents/", json={"message": "first", "session_id": "s1"})
        second = client.post("/agents/", json={"message": "second", "session_id": "s1"})
    finally:
        agent_routes._chat_usecase._marketing_agent._llm = original_llm
        agent_routes._chat_usecase._rag_repository = original_rag_usecase
        agent_routes._chat_usecase._marketing_agent._rag_repository = original_rag_agent

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == {
        "message": "reply:Use the following retrieved context when relevant.\n- ctx:first:1\n- ctx:first:2\n\nUser message: first:history=0",
        "session_id": "s1",
        "rag_results": ["ctx:first:1", "ctx:first:2"],
    }
    assert second.json() == {
        "message": "reply:Use the following retrieved context when relevant.\n- ctx:second:1\n- ctx:second:2\n\nUser message: second:history=1",
        "session_id": "s1",
        "rag_results": ["ctx:second:1", "ctx:second:2"],
    }
    assert len(MEMORY["s1"].message_history) == 2


def test_post_agents_generates_session_id_when_missing():
    MEMORY.clear()
    fake_llm = _FakeLlm()
    fake_rag = _FakeRagRepository()
    original_llm = agent_routes._chat_usecase._marketing_agent._llm
    original_rag_usecase = agent_routes._chat_usecase._rag_repository
    original_rag_agent = agent_routes._chat_usecase._marketing_agent._rag_repository
    agent_routes._chat_usecase._marketing_agent._llm = fake_llm
    agent_routes._chat_usecase._rag_repository = fake_rag
    agent_routes._chat_usecase._marketing_agent._rag_repository = fake_rag
    client = TestClient(app)

    try:
        response = client.post("/agents/", json={"message": "missing session"})
    finally:
        agent_routes._chat_usecase._marketing_agent._llm = original_llm
        agent_routes._chat_usecase._rag_repository = original_rag_usecase
        agent_routes._chat_usecase._marketing_agent._rag_repository = original_rag_agent

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == (
        "reply:Use the following retrieved context when relevant.\n"
        "- ctx:missing session:1\n"
        "- ctx:missing session:2\n\n"
        "User message: missing session:history=0"
    )
    assert body["rag_results"] == ["ctx:missing session:1", "ctx:missing session:2"]
    assert isinstance(body["session_id"], str)
    assert body["session_id"]
    UUID(body["session_id"])


def test_post_agents_rag_ingest_returns_chunks_added():
    fake_rag = _FakeRagRepository()
    original_rag_usecase = agent_routes._chat_usecase._rag_repository
    original_rag_agent = agent_routes._chat_usecase._marketing_agent._rag_repository
    agent_routes._chat_usecase._rag_repository = fake_rag
    agent_routes._chat_usecase._marketing_agent._rag_repository = fake_rag
    client = TestClient(app)

    try:
        response = client.post(
            "/agents/rag",
            json={"content": "new campaign guidance", "content_type": "text"},
        )
    finally:
        agent_routes._chat_usecase._rag_repository = original_rag_usecase
        agent_routes._chat_usecase._marketing_agent._rag_repository = original_rag_agent

    assert response.status_code == 200
    assert response.json() == {"chunks_added": 2}
