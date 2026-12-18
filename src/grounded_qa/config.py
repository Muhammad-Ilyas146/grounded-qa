from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings come from environment variables (or a .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    docs_dir: str = "data/corpus"
    cache_dir: str = ".cache"

    # Chunking
    chunk_words: int = 120
    chunk_overlap: int = 20
    contextual_headers: bool = True  # prepend "Document > Section" to each chunk before indexing

    # Retrieval
    retriever: Literal["bm25", "dense", "hybrid"] = "bm25"
    top_k: int = 5
    embeddings: Literal["fastembed", "openai"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Generation (any OpenAI-compatible endpoint: OpenAI, Gemini, Groq, Ollama...)
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    judge_model: str | None = None  # defaults to llm_model

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key or self.llm_base_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()
