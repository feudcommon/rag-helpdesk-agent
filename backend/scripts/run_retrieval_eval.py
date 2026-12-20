"""Evaluates retrieval quality on the question set and helps you choose RERANK_THRESHOLD.

Run from the backend folder AFTER the sample documents are indexed:
    uv run python -m scripts.run_retrieval_eval

It loads the real models, so the first run takes a little while.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from app.api.deps import get_retriever
from app.core.exceptions import AppError
from app.evaluation.metrics import load_eval_set
from app.evaluation.runner import evaluate, format_report
from app.retrieval.vector_store.factory import get_vector_store

DEFAULT_SET = Path(__file__).resolve().parents[2] / "evaluation" / "eval_set.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval evaluation")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_SET)
    parser.add_argument("--save", type=Path, help="also write the full results as JSON")
    args = parser.parse_args()

    if get_vector_store().count() == 0:
        sys.exit(
            "The knowledge base is empty. Index the samples first: python -m scripts.load_samples"
        )
    items = load_eval_set(args.eval_set)
    try:
        report = evaluate(get_retriever(), items)
    except AppError as exc:
        sys.exit(f"Error: {exc.message}")
    print(format_report(report))
    if args.save:
        args.save.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        print(f"\nFull results saved to {args.save}")


if __name__ == "__main__":
    main()
