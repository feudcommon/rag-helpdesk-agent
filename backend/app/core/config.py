"""Central application configuration.

All settings come from environment variables (or a local `.env` file), validated by
Pydantic at startup. If something is missing or malformed the app fails immediately
with a clear message instead of failing later in the middle of a request.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]  # .../backend


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    app_name: str = "RAG Helpdesk Agent"
    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173"

    # Admin protection
    admin_api_key: str = Field(default="change-me", min_length=1)

    # Database
    database_url: str = f"sqlite:///{BASE_DIR / 'data' / 'helpdesk.db'}"

    # Storage
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    chroma_collection: str = "helpdesk_chunks"
    max_upload_mb: int = Field(default=20, ge=1, le=200)

    # Embeddings (local sentence-transformers model)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # bge models work best when queries (not documents) carry this instruction prefix.
    # Set to an empty string for models that don't use one.
    embedding_query_instruction: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    # Chunking
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0)
    min_chunk_chars: int = Field(default=30, ge=1)

    # Retrieval
    retrieval_top_k: int = Field(default=4, ge=1, le=20)  # chunks handed to the LLM
    retrieval_candidate_k: int = Field(default=20, ge=1, le=200)  # per search method
    retrieval_rerank_pool: int = Field(default=15, ge=1, le=100)  # chunks the reranker reads
    retrieval_rrf_k: int = Field(default=60, ge=1)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Minimum reranker score (0-1) for a chunk to count as evidence. This is the
    # "do I know the answer?" gate. Tune it with `scripts/run_retrieval_eval.py`.
    rerank_threshold: float = Field(default=0.2, ge=0.0, le=1.0)

    # Chat / generation. Budgets are in characters (about 4 characters per token) and kept small
    # on purpose: Ollama's OpenAI-compatible endpoint cannot change its context window per request.
    max_message_chars: int = Field(default=2000, ge=50, le=10000)
    context_max_chars: int = Field(default=4500, ge=500)  # document passages in the prompt
    history_max_messages: int = Field(default=6, ge=0, le=40)  # recent turns sent to the LLM
    history_max_chars: int = Field(default=2000, ge=0)
    history_assistant_max_chars: int = Field(default=500, ge=50)  # old answers are shortened
    answer_max_tokens: int = Field(default=500, ge=50, le=4000)

    # Startup behaviour (disabled in tests)
    run_startup_tasks: bool = True

    # LLM (any OpenAI-compatible endpoint)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.1:8b"
    llm_api_key: str = "ollama"
    llm_timeout_seconds: float = 120.0
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Invalid LOG_LEVEL: {value}")
        return level

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor, used as a FastAPI dependency."""
    return Settings()
