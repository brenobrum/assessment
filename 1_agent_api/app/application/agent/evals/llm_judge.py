"""Structured LLM-as-judge helper for pydantic_evals metrics."""

from __future__ import annotations

from pydantic import BaseModel, Field

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


class JudgeVerdict(BaseModel):
    """Scalar score plus short rationale for reporting."""

    score: float = Field(ge=0.0, le=1.0, description="Continuous score from 0 (worst) to 1 (best).")
    reason: str = Field(default="", description="One or two sentences justifying the score.")


def build_judge_agent(*, api_key: str, model: str):
    return Agent(
        model=OpenAIChatModel(model, provider=OpenAIProvider(api_key=api_key)),
        output_type=JudgeVerdict,
        system_prompt=(
            "You score model outputs for offline evaluation. Be strict but fair. "
            "Return only the structured verdict fields."
        ),
    )
