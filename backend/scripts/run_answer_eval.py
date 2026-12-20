"""Evaluates the full chat pipeline (retrieval + generation + citations) on the question set.

Run from the backend folder with the server's models available and Ollama running:
    uv run python -m scripts.run_answer_eval                 # automatic checks
    uv run python -m scripts.run_answer_eval --limit 10      # quick trial on the first 10
    uv run python -m scripts.run_answer_eval --judge         # adds LLM-as-judge (slower)

With a local 8B model each question takes several seconds, so the full set takes minutes.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from app.api.deps import get_chat_service
from app.core.exceptions import AppError
from app.evaluation.answer_eval import evaluate_answers, format_answer_report
from app.evaluation.metrics import EvalItem, load_eval_set
from app.generation.llm.factory import get_llm_provider
from app.retrieval.vector_store.factory import get_vector_store

DEFAULT_SET = Path(__file__).resolve().parents[2] / "evaluation" / "eval_set.json"


def _progress(number: int, total: int, item: EvalItem, outcome: str) -> None:
    print(f"[{number}/{total}] {outcome:9s} {item.question}", flush=True)


async def run(args: argparse.Namespace) -> None:
    items = load_eval_set(args.eval_set)
    if args.limit:
        # keep a mix of both kinds when trimming
        answerable = [i for i in items if i.answerable][: max(1, args.limit * 3 // 4)]
        unanswerable = [i for i in items if not i.answerable][: max(1, args.limit // 4)]
        items = answerable + unanswerable
    judge = get_llm_provider() if args.judge else None
    report = await evaluate_answers(get_chat_service(), items, judge=judge, progress=_progress)
    print("\n" + format_answer_report(report))
    if args.save:
        args.save.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        print(f"\nFull results saved to {args.save}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer-level evaluation")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_SET)
    parser.add_argument("--limit", type=int, help="evaluate only a subset (faster)")
    parser.add_argument("--judge", action="store_true", help="add LLM-as-judge checks")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if get_vector_store().count() == 0:
        sys.exit(
            "The knowledge base is empty. Index the samples first: python -m scripts.load_samples"
        )
    try:
        asyncio.run(run(args))
    except AppError as exc:
        sys.exit(f"Error: {exc.message}")


if __name__ == "__main__":
    main()
