"""Guards the evaluation set and runs the whole evaluation pipeline on the real sample documents."""

from pathlib import Path

import pytest

from app.core.config import Settings
from app.evaluation.metrics import load_eval_set
from app.evaluation.runner import STAGES, evaluate, format_report
from app.ingestion.chunker import Chunker
from app.ingestion.cleaner import clean_pages
from app.ingestion.loaders import load_document
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.keyword import KeywordSearcher
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store.chroma_store import ChromaVectorStore
from tests.fakes import HashingEmbedder, OverlapReranker

ROOT = Path(__file__).resolve().parents[3]
SAMPLES = ROOT / "data" / "sample_documents"
EVAL_SET = ROOT / "evaluation" / "eval_set.json"


def test_eval_set_has_both_kinds_of_questions() -> None:
    items = load_eval_set(EVAL_SET)
    assert sum(i.answerable for i in items) >= 30
    assert sum(not i.answerable for i in items) >= 8
    assert len({i.id for i in items}) == len(items)


def test_every_expected_text_sits_inside_exactly_one_chunk_of_its_file() -> None:
    """With the DEFAULT chunking settings, so changing them can't silently invalidate the set."""
    defaults = Settings(_env_file=None)  # type: ignore[call-arg]
    chunker = Chunker(defaults.chunk_size, defaults.chunk_overlap, defaults.min_chunk_chars)
    chunks: dict[str, list[str]] = {}
    for path in SAMPLES.iterdir():
        kind = path.suffix.lstrip(".")
        pages = clean_pages(load_document(path, kind), kind)
        chunks[path.name] = [c.text.lower() for c in chunker.split(pages, path.stem, path.name)]
    for item in load_eval_set(EVAL_SET):
        if item.answerable:
            assert item.expected_file in chunks, item.id
            found = sum(item.must_contain.lower() in t for t in chunks[item.expected_file])  # type: ignore[union-attr]
            assert found == 1, f"{item.id}: {item.must_contain!r} found in {found} chunks"


@pytest.fixture
def sample_retriever(tmp_path: Path) -> Retriever:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="eval_test")
    embedder = HashingEmbedder()
    defaults = Settings(_env_file=None)  # type: ignore[call-arg]
    pipeline = IngestionPipeline(
        embedder,
        store,
        Chunker(defaults.chunk_size, defaults.chunk_overlap, defaults.min_chunk_chars),
    )
    for path in SAMPLES.iterdir():
        pipeline.process(path, path.suffix.lstrip("."), path.stem, path.name)
    return Retriever(embedder, store, KeywordSearcher(store), OverlapReranker(), threshold=0.5)


def test_full_evaluation_runs_and_produces_a_sane_report(sample_retriever: Retriever) -> None:
    items = load_eval_set(EVAL_SET)
    report = evaluate(sample_retriever, items)

    assert report.n_answerable + report.n_unanswerable == len(items)
    assert set(report.stages) == set(STAGES)
    for metrics in report.stages.values():
        assert 0 <= metrics.hit_at_1 <= metrics.hit_at_3 <= metrics.hit_at_5 <= 1
        assert 0 <= metrics.mrr <= 1
    assert len(report.answerable_scores) == report.n_answerable
    assert len(report.unanswerable_scores) == report.n_unanswerable
    assert report.recommended_threshold is not None
    assert report.current_threshold == 0.5
    # Even the stand-in models should find the exact error-code chunk through keyword search.
    assert report.stages["keyword"].hit_at_5 > 0.3

    text = format_report(report)
    assert "hybrid + reranker" in text and "recommended RERANK_THRESHOLD" in text
