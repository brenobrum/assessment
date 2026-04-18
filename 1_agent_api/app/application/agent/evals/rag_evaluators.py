"""Faithfulness and answer-relevance evaluators using pydantic_evals + LLM-as-judge.

We intentionally avoid RAGAS as a runtime dependency: it pulls a larger stack and is oriented
to batch pipelines, while this service already uses pydantic-ai. Two focused LLM judges with
structured outputs give interpretable scores with minimal integration surface and match the
RAGAS-style definitions (groundedness in retrieved text; topical relevance to the question).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext

from app.application.agent.evals.llm_judge import JudgeVerdict, build_judge_agent
from app.application.agent.evals.types import RagEvalInputs, RagEvalMetadata


JudgeFn = Callable[[str], Awaitable[JudgeVerdict]]


@dataclass
class FaithfulnessToRetrievedChunks(Evaluator[RagEvalInputs, str, RagEvalMetadata]):
    """Whether substantive claims in the answer are supported by retrieved chunks (entailment-style)."""

    evaluation_name: str = "faithfulness"
    judge_model: str = "gpt-4o-mini"
    _api_key: str | None = None
    _agent: Any = field(default=None, repr=False)
    _run_judge: JudgeFn | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._run_judge is None and self._api_key is not None and self._agent is None:
            self._agent = build_judge_agent(api_key=self._api_key, model=self.judge_model)

    async def _invoke_judge(self, user_prompt: str) -> JudgeVerdict:
        if self._run_judge is not None:
            return await self._run_judge(user_prompt)
        if self._agent is None:
            raise ValueError("FaithfulnessToRetrievedChunks requires _api_key or _run_judge")
        result = await self._agent.run(user_prompt)
        return result.output

    async def evaluate(
        self, ctx: EvaluatorContext[RagEvalInputs, str, RagEvalMetadata]
    ) -> EvaluationReason:
        chunks = (ctx.metadata.retrieved_chunks if ctx.metadata is not None else []) or []
        if not chunks:
            return EvaluationReason(
                value=0.0,
                reason="No retrieved chunks; faithfulness is undefined — scored as 0.",
            )
        joined = "\n\n---\n\n".join(chunks)
        prompt = (
            "You evaluate **faithfulness** (groundedness in evidence).\n\n"
            "Retrieved chunks (only source of truth):\n"
            f"{joined}\n\n"
            "User question:\n"
            f"{ctx.inputs.question}\n\n"
            "Candidate answer:\n"
            f"{ctx.output}\n\n"
            "Score 1.0 if every substantive factual claim in the candidate answer is directly supported "
            "or clearly paraphrased by the chunks; deduct heavily for any unsupported or contradictory claim. "
            "Pure opinion or generic advice with no factual anchor may score low if it asserts specifics "
            "not in the chunks. Output score and reason."
        )
        verdict = await self._invoke_judge(prompt)
        return EvaluationReason(value=verdict.score, reason=verdict.reason)


@dataclass
class AnswerRelevance(Evaluator[RagEvalInputs, str, RagEvalMetadata]):
    """Whether the answer addresses the question; gold answer guides intent, not verbatim match."""

    evaluation_name: str = "answer_relevance"
    judge_model: str = "gpt-4o-mini"
    _api_key: str | None = None
    _agent: Any = field(default=None, repr=False)
    _run_judge: JudgeFn | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._run_judge is None and self._api_key is not None and self._agent is None:
            self._agent = build_judge_agent(api_key=self._api_key, model=self.judge_model)

    async def _invoke_judge(self, user_prompt: str) -> JudgeVerdict:
        if self._run_judge is not None:
            return await self._run_judge(user_prompt)
        if self._agent is None:
            raise ValueError("AnswerRelevance requires _api_key or _run_judge")
        result = await self._agent.run(user_prompt)
        return result.output

    async def evaluate(
        self, ctx: EvaluatorContext[RagEvalInputs, str, RagEvalMetadata]
    ) -> EvaluationReason:
        gold = ctx.expected_output
        gold_block = (
            f"Reference (expected) answer (for intent only; candidate need not match wording):\n{gold}\n\n"
            if gold
            else ""
        )
        prompt = (
            "You evaluate **answer relevance**.\n\n"
            f"User question:\n{ctx.inputs.question}\n\n"
            f"{gold_block}"
            f"Candidate answer:\n{ctx.output}\n\n"
            "Score 1.0 if the candidate directly and completely addresses the question's intent; "
            "penalize tangents, refusals without cause, or missing key parts of what was asked. "
            "The reference answer (if any) shows the desired topic coverage but paraphrases are fine. "
            "Output score and reason."
        )
        verdict = await self._invoke_judge(prompt)
        return EvaluationReason(value=verdict.score, reason=verdict.reason)
