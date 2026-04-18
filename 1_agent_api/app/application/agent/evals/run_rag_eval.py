"""Run pydantic_evals on the JSON pair set (pergunta, resposta esperada, candidata, chunks).

Usage (from repo `assessment/`):

    # Juiz LLM (requer OPENAI_API_KEY no ambiente ou em `.env`)
    uv run python -m app.application.agent.evals.run_rag_eval

    # Sem chamadas à API (scores fixos de stub — apenas smoke test)
    uv run python -m app.application.agent.evals.run_rag_eval --stub

    # Arquivo de pares customizado
    uv run python -m app.application.agent.evals.run_rag_eval --pairs path/to.json

O "task" avaliado é a identidade na resposta candidata; as métricas vêm só dos evaluators.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from pydantic_evals.reporting import EvaluationReport

from app.application.agent.evals.load_eval_pairs import build_dataset
from app.application.agent.evals.types import RagEvalInputs, RagEvalMetadata
from app.infra.config.env import settings


async def _identity_answer(inputs: RagEvalInputs) -> str:
    return inputs.answer


def print_eval_summary(report: EvaluationReport[RagEvalInputs, str, RagEvalMetadata]) -> None:
    """Print per-case scores and dataset averages."""
    rows = []
    for case in report.cases:
        f = case.scores.get("faithfulness")
        r = case.scores.get("answer_relevance")
        fv = float(f.value) if f is not None else float("nan")
        rv = float(r.value) if r is not None else float("nan")
        fr = (f.reason or "").replace("\n", " ")[:120] if f else ""
        rr = (r.reason or "").replace("\n", " ")[:120] if r else ""
        rows.append((case.name, fv, rv, fr, rr))

    w_name = max(len("case"), max(len(x[0]) for x in rows))
    print()
    print(f"{'case':<{w_name}}  faithfulness  answer_relevance")
    print(f"{'-' * w_name}  ------------  ----------------")
    for name, fv, rv, _, _ in rows:
        print(f"{name:<{w_name}}  {fv:12.3f}  {rv:16.3f}")

    agg = report.averages()
    if agg is not None and agg.scores:
        print()
        print(
            "Médias:",
            " ".join(f"{k}={v:.3f}" for k, v in sorted(agg.scores.items())),
        )

    print()
    print("Notas breves (primeiros motivos):")
    for name, fv, rv, fr, rr in rows:
        print(f"- **{name}** — faithfulness={fv:.2f}: {fr}")
        print(f"  — answer_relevance={rv:.2f}: {rr}")


async def _async_main(pairs: Path | None, stub: bool, max_concurrency: int | None) -> int:
    api_key = None if stub else settings.openai_api_key
    dataset = build_dataset(pairs_path=pairs, openai_api_key=api_key, stub_judge=stub)
    report = await dataset.evaluate(
        _identity_answer,
        progress=not stub,
        max_concurrency=max_concurrency,
    )
    report.print()
    print_eval_summary(report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG pair evaluation (pydantic_evals + LLM judge).")
    parser.add_argument(
        "--pairs",
        type=Path,
        default=None,
        help="JSON com casos (padrão: app/application/agent/evals/data/rag_eval_pairs.json)",
    )
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Não chama OpenAI; juiz fixo para smoke test.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=4,
        help="Concorrência máxima ao rodar casos (default: 4).",
    )
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_async_main(args.pairs, args.stub, args.max_concurrency))
    except Exception as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
