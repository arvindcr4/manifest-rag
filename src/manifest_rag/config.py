"""Runtime configuration via environment variables (prefix ``MANIFEST_``)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MANIFEST_", env_file=".env", extra="ignore")

    # Paths
    corpus_dir: Path = Path("data/corpus")
    index_dir: Path = Path("data/index")

    # Chunking
    chunk_max_tokens: int = 512
    chunk_overlap_tokens: int = 64

    # Retrieval (local models — see docs/DECISIONS.md D-007)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retrieval_top_k: int = 20
    rerank_top_k: int = 5
    rrf_k: int = 60

    # Generation
    llm_model: str = "claude-sonnet-4-5"
    llm_api_base: str | None = None
    llm_api_key: str | None = None

    # Corrective agent
    max_corrective_rounds: int = 2


@lru_cache
def get_settings() -> Settings:
    return Settings()
