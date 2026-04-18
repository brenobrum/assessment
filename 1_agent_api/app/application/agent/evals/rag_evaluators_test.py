from pydantic_evals import Case, Dataset

from app.application.agent.evals.llm_judge import JudgeVerdict
from app.application.agent.evals.rag_evaluators import AnswerRelevance, FaithfulnessToRetrievedChunks
from app.application.agent.evals.types import RagEvalInputs, RagEvalMetadata


async def _identity_answer(inputs: RagEvalInputs) -> str:
    return inputs.answer


async def _stub_judge(prompt: str) -> JudgeVerdict:
    if "**faithfulness**" in prompt:
        return JudgeVerdict(score=0.7, reason="stub faithfulness")
    return JudgeVerdict(score=0.85, reason="stub relevance")


def test_faithfulness_zero_without_chunks():
    dataset = Dataset(
        name="t",
        cases=[
            Case(
                name="no_ctx",
                inputs=RagEvalInputs(question="Q?", answer="A."),
                metadata=RagEvalMetadata(retrieved_chunks=[]),
            ),
        ],
        evaluators=[
            FaithfulnessToRetrievedChunks(_run_judge=_stub_judge),
        ],
    )
    report = dataset.evaluate_sync(_identity_answer, progress=False)
    row = report.cases[0]
    assert row.scores["faithfulness"].value == 0.0
    assert "No retrieved chunks" in (row.scores["faithfulness"].reason or "")


def test_evaluators_use_stub_judge_scores():
    dataset = Dataset(
        name="t",
        cases=[
            Case(
                name="one",
                inputs=RagEvalInputs(question="What is X?", answer="X is 2."),
                expected_output="X equals two.",
                metadata=RagEvalMetadata(retrieved_chunks=["Document: X is 2."]),
            ),
        ],
        evaluators=[
            FaithfulnessToRetrievedChunks(_run_judge=_stub_judge),
            AnswerRelevance(_run_judge=_stub_judge),
        ],
    )
    report = dataset.evaluate_sync(_identity_answer, progress=False)
    row = report.cases[0]
    assert row.scores["faithfulness"].value == 0.7
    assert row.scores["answer_relevance"].value == 0.85
