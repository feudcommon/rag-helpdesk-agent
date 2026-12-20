from functools import lru_cache

from app.core.config import get_settings
from app.retrieval.embeddings.base import EmbeddingProvider
from app.retrieval.embeddings.sentence_transformer import SentenceTransformerEmbedder


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    s = get_settings()
    return SentenceTransformerEmbedder(
        model_name=s.embedding_model,
        query_instruction=s.embedding_query_instruction,
        batch_size=s.embedding_batch_size,
    )
