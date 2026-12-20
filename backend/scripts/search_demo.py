"""Runs a plain semantic (dense) search against the indexed knowledge base.

This is the core of retrieval, shown in isolation, before we add keyword search and
reranking. From the backend folder:
    uv run python -m scripts.search_demo "how do I reset my router" --k 3
"""

import argparse
import sys

from app.core.exceptions import AppError
from app.retrieval.embeddings.factory import get_embedding_provider
from app.retrieval.vector_store.factory import get_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search over the knowledge base")
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=3, help="number of results (top-k)")
    args = parser.parse_args()

    store = get_vector_store()
    print(f"Chunks in the index: {store.count()}\n")
    try:
        query_vector = get_embedding_provider().embed_query(args.query)  # question -> vector
    except AppError as exc:
        sys.exit(f"Error: {exc.message}")
    for rank, hit in enumerate(store.search(query_vector, args.k), start=1):
        where = f"page {hit.chunk.page}" if hit.chunk.page else "no page"
        print(f"#{rank}  similarity={hit.score:.3f}  {hit.chunk.filename} ({where})")
        print("    " + hit.chunk.text[:300].replace("\n", " ") + "...\n")


if __name__ == "__main__":
    main()
