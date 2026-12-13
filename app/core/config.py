from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "WealthMind Advisory Assistant"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "production"

    # Models & Hardware Residency (RTX 2050 4GB VRAM)
    LLM_MODEL_NAME: str = "qwen3:4b-instruct-2507-q4_K_M"
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DEVICE: str = "cpu"  # Keeps ~350 MB VRAM free for Ollama
    NUM_CTX: int = 6000
    NUM_PREDICT: int = 1200
    TEMPERATURE: float = 0

    # Frozen V3 Retrieval Hyperparameters
    TOP_K: int = 7
    CANDIDATE_K: int = 20
    MIN_DENSE_SIMILARITY: float = 0.50
    MIN_BM25_SCORE: float = 2.5

    # Ollama Runtime
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_KEEP_ALIVE: str = "30m"
    OLLAMA_TIMEOUT_SEC: float = 120.0

    # Paths & Audit Logging
    CHROMA_PERSIST_DIR: str = "datasets/chroma_db"
    CORPUS_CHUNKS_PATH: str = "datasets/processed/chunks.json"
    AUDIT_LOG_PATH: str = "logs/advisory_audit.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()