from functools import lru_cache

from app.core.config import get_settings
from app.retrieval.rerankers.base import Reranker
from app.retrieval.rerankers.cross_encoder import CrossEncoderReranker


@lru_cache
def get_reranker() -> Reranker:
    return CrossEncoderReranker(model_name=get_settings().reranker_model)
