"""Session transcript aligned with Pydantic AI `message_history` / `ModelMessage` types."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, field_validator
from pydantic_ai import ModelMessage, ModelMessagesTypeAdapter


class History(BaseModel):
    """Conversation state serializable as Pydantic AI `list[ModelMessage]`."""

    session_id: str
    message_history: list[ModelMessage] = Field(
        default_factory=list,
        description="Same shape as `Agent.run(..., message_history=)` (requests and model responses).",
    )

    @field_validator("message_history", mode="before")
    @classmethod
    def _coerce_message_history(cls, value: object) -> list[ModelMessage]:
        if value is None:
            return []
        return list(ModelMessagesTypeAdapter.validate_python(value))

    def dump_message_history_json(self) -> bytes:
        """Serialize `message_history` using Pydantic AI's message TypeAdapter (JSON bytes)."""
        return ModelMessagesTypeAdapter.dump_json(self.message_history)

    @classmethod
    def from_message_history_json(cls, session_id: str, data: bytes | str) -> Self:
        """Restore `message_history` from JSON produced by `dump_message_history_json` or the library."""
        messages = ModelMessagesTypeAdapter.validate_json(data)
        return cls(session_id=session_id, message_history=list(messages))
