from functools import lru_cache

from app.core.config import get_settings
from app.retrieval.vector_store.base import VectorStore
from app.retrieval.vector_store.chroma_store import ChromaVectorStore


@lru_cache
def get_vector_store() -> VectorStore:
    s = get_settings()
    s.chroma_dir.mkdir(parents=True, exist_ok=True)
    return ChromaVectorStore(persist_dir=s.chroma_dir, collection_name=s.chroma_collection)
