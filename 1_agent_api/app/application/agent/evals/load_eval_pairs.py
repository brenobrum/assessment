"""Load evaluation pairs from `data/rag_eval_pairs.json` into pydantic_evals cases."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic_evals import Case, Dataset

from app.application.agent.evals.rag_evaluators import AnswerRelevance, FaithfulnessToRetrievedChunks
from app.application.agent.evals.types import RagEvalInputs, RagEvalMetadata


@dataclass(frozen=True)
class RawEvalCase:
    name: str
    question: str
    expected_answer: str
    candidate_answer: str
    retrieved_chunks: list[str]


def default_pairs_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "rag_eval_pairs.json"


def load_raw_cases(path: Path | None = None) -> tuple[str, list[RawEvalCase]]:
    p = path or default_pairs_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    name = str(data.get("name", "rag_eval"))
    raw = data["cases"]
    cases = [
        RawEvalCase(
            name=str(c["name"]),
            question=str(c["question"]),
            expected_answer=str(c["expected_answer"]),
            candidate_answer=str(c["candidate_answer"]),
            retrieved_chunks=list(c.get("retrieved_chunks", [])),
        )
        for c in raw
    ]
    return name, cases


def build_dataset(
    *,
    pairs_path: Path | None = None,
    openai_api_key: str | None = None,
    stub_judge: bool = False,
) -> Dataset[RagEvalInputs, str, RagEvalMetadata]:
    from app.application.agent.evals.llm_judge import JudgeVerdict

    dataset_name, rows = load_raw_cases(pairs_path)
    judge_kw: dict = {}
    if stub_judge:

        async def _stub(prompt: str) -> JudgeVerdict:
            if "**faithfulness**" in prompt:
                return JudgeVerdict(score=0.75, reason="stub")
            return JudgeVerdict(score=0.8, reason="stub")

        judge_kw["_run_judge"] = _stub
    else:
        if not openai_api_key:
            raise ValueError("openai_api_key is required when stub_judge is False")
        judge_kw["_api_key"] = openai_api_key

    cases = [
        Case(
            name=row.name,
            inputs=RagEvalInputs(question=row.question, answer=row.candidate_answer),
            expected_output=row.expected_answer,
            metadata=RagEvalMetadata(retrieved_chunks=row.retrieved_chunks),
        )
        for row in rows
    ]
    return Dataset(
        name=dataset_name,
        cases=cases,
        evaluators=[
            FaithfulnessToRetrievedChunks(**judge_kw),
            AnswerRelevance(**judge_kw),
        ],
    )
