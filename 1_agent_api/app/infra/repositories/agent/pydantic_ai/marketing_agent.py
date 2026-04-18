"""Marketing assistant graph with RAG + Reply nodes backed by pydantic-ai."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import Agent, ModelMessage
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_graph import BaseNode, End, Graph, GraphRunContext

from app.infra.config.env import settings
from app.domain.repositories.memory.memory_repository import MemoryRepository
from app.domain.repositories.rag.rag_repository import RagRepository


@dataclass
class MarketingState:
    """Per-run state: user text, retrieved context, and conversation history."""

    user_message: str
    rag_context: list[str] = field(default_factory=list)
    message_history: list[ModelMessage] = field(default_factory=list)
    assistant_reply: str = ""


@dataclass
class Rag(BaseNode[MarketingState, None, str]):
    """Retrieve relevant context before generating the final answer."""

    rag_repository: RagRepository
    llm: Any

    async def run(self, ctx: GraphRunContext[MarketingState, None]) -> "Reply":
        ctx.state.rag_context = await self.rag_repository.retrieve_context(ctx.state.user_message)
        return Reply(llm=self.llm)


@dataclass
class Reply(BaseNode[MarketingState, None, str]):
    """Generate the final response using conversation history and optional RAG context."""

    llm: Any

    async def run(self, ctx: GraphRunContext[MarketingState, None]) -> End[str]:
        prompt = ctx.state.user_message
        if ctx.state.rag_context:
            context_lines = "\n".join(f"- {snippet}" for snippet in ctx.state.rag_context)
            prompt = (
                "Use the following retrieved context when relevant.\n"
                f"{context_lines}\n\n"
                f"User message: {ctx.state.user_message}"
            )
        result = await self.llm.run(
            prompt,
            message_history=ctx.state.message_history,
        )
        ctx.state.message_history[:] = result.all_messages()
        ctx.state.assistant_reply = str(result.output)
        return End(ctx.state.assistant_reply)


class MarketingAgent:
    """Runs the marketing graph (Rag → Reply → End)."""

    _graph = Graph(
        nodes=(Rag, Reply),
        name="marketing_agent",
    )

    def __init__(
        self,
        *,
        openai_api_key: str | None = None,
        memory_repository: MemoryRepository,
        rag_repository: RagRepository,
        llm: Any | None = None,
    ) -> None:
        self._memory_repository = memory_repository
        self._rag_repository = rag_repository
        if llm is not None:
            self._llm = llm
        else:
            api_key = openai_api_key if openai_api_key is not None else settings.openai_api_key
            self._llm = Agent(
                model=OpenAIChatModel(
                    "gpt-5.2",
                    provider=OpenAIProvider(api_key=api_key),
                ),
                output_type=str,
                system_prompt=(
                    "You are a concise marketing assistant. Answer the user's message in plain language, "
                    "with practical marketing guidance when relevant."
                ),
            )

    async def run(self, user_message: str, session_id: str) -> tuple[str, list[str]]:
        record = await self._memory_repository.get_memory(session_id)
        state = MarketingState(
            user_message=user_message,
            message_history=list(record.message_history),
        )
        graph_result = await self._graph.run(
            Rag(rag_repository=self._rag_repository, llm=self._llm),
            state=state,
        )
        record.message_history = list(state.message_history)
        await self._memory_repository.save_memory(session_id, record)
        return graph_result.output, list(state.rag_context)
