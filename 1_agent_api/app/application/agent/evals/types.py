"""Typed payloads for RAG quality evaluation with pydantic_evals."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RagEvalMetadata(BaseModel):
    """Per-case context supplied to evaluators (not passed through the evaluated task)."""

    retrieved_chunks: list[str] = Field(default_factory=list)


class RagEvalInputs(BaseModel):
    """What we evaluate: the user question and the candidate answer."""

    question: str
    answer: str
