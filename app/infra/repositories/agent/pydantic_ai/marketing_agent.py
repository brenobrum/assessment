"""Marketing assistant as a pydantic-graph with a single Reply node backed by pydantic-ai."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import Agent, ModelMessage
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_graph import BaseNode, End, Graph, GraphRunContext

from app.infra.config.env import settings
from app.domain.repositories.memory.memory_repository import MemoryRepository


@dataclass
class MarketingState:
    """Per-run state: latest user text and the Pydantic AI message history for this session."""

    user_message: str
    message_history: list[ModelMessage] = field(default_factory=list)
    assistant_reply: str = ""


@dataclass
class Reply(BaseNode[MarketingState, None, str]):
    """Single graph node: one `Agent.run` with `message_history`, then end with the reply text."""

    llm: Any

    async def run(self, ctx: GraphRunContext[MarketingState, None]) -> End[str]:
        result = await self.llm.run(
            ctx.state.user_message,
            message_history=ctx.state.message_history,
        )
        ctx.state.message_history[:] = result.all_messages()
        ctx.state.assistant_reply = str(result.output)
        return End(ctx.state.assistant_reply)


class MarketingAgent:
    """Runs the one-node marketing graph (Reply → End)."""

    _graph = Graph(
        nodes=(Reply,),
        name="marketing_agent",
    )

    def __init__(
        self,
        *,
        openai_api_key: str | None = None,
        memory_repository: MemoryRepository,
        llm: Any | None = None,
    ) -> None:
        self._memory_repository = memory_repository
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

    async def run(self, user_message: str, session_id: str) -> str:
        record = await self._memory_repository.get_memory(session_id)
        state = MarketingState(
            user_message=user_message,
            message_history=list(record.message_history),
        )
        graph_result = await self._graph.run(
            Reply(llm=self._llm),
            state=state,
        )
        record.message_history = list(state.message_history)
        await self._memory_repository.save_memory(session_id, record)
        return graph_result.output
