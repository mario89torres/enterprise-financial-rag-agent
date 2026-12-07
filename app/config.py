"""Runtime settings read from environment variables (and an optional .env file).

Kept dependency-free so tests and CI can import it without extra packages.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load .env when python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Settings:
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))
    gemini_model_name: str = field(default_factory=lambda: _env("GEMINI_MODEL_NAME", "gemini-2.5-flash"))

    # Dense retrieval. Set EMBEDDING_MODEL_NAME="" to run lexical-only (BM25).
    embedding_model_name: str = field(default_factory=lambda: _env("EMBEDDING_MODEL_NAME", "BAAI/bge-m3"))
    chroma_persist_dir: str = field(default_factory=lambda: _env("CHROMA_PERSIST_DIR", ""))

    data_raw_dir: str = field(default_factory=lambda: _env("DATA_RAW_DIR", str(Path(__file__).resolve().parents[1] / "data" / "raw_docs")))

    # Retrieval tuning
    rrf_k: int = field(default_factory=lambda: int(_env("RRF_K", "60")))
    candidate_pool: int = field(default_factory=lambda: int(_env("CANDIDATE_POOL", "8")))

    @property
    def model_name(self) -> str:  # backwards compatibility
        return self.gemini_model_name


settings = Settings()
