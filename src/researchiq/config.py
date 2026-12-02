"""Runtime configuration, read from ``RIQ_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    data_dir: Path = Path("./storage")
    chroma_path: str = ""  # "" = in memory
    collection: str = "researchiq"

    embedding_backend: str = "auto"  # auto | bge | lsa | hashing
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_backend: str = "auto"  # auto | bge | lexical | none
    reranker_model: str = "BAAI/bge-reranker-base"

    llm_backend: str = "auto"  # auto | anthropic | openai | ollama | extractive
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4o-mini"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    chunk_chars: int = 700
    chunk_overlap_chars: int = 100
    top_k: int = 5
    faithfulness_threshold: float = 0.5
    abstain_coverage: float = 0.05
    memory_turns: int = 6

    api_key: str = ""
    max_upload_mb: int = 40
    allowed_extensions: tuple[str, ...] = field(default=(".pdf",))

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = Path(_env("RIQ_DATA_DIR", "./storage"))
        return cls(
            data_dir=data_dir,
            chroma_path=_env("RIQ_CHROMA_PATH", str(data_dir / "chroma")),
            collection=_env("RIQ_COLLECTION", "researchiq"),
            embedding_backend=_env("RIQ_EMBEDDING_BACKEND", "auto"),
            embedding_model=_env("RIQ_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            reranker_backend=_env("RIQ_RERANKER_BACKEND", "auto"),
            reranker_model=_env("RIQ_RERANKER_MODEL", "BAAI/bge-reranker-base"),
            llm_backend=_env("RIQ_LLM_BACKEND", "auto"),
            anthropic_model=_env("RIQ_ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            openai_model=_env("RIQ_OPENAI_MODEL", "gpt-4o-mini"),
            ollama_url=_env("RIQ_OLLAMA_URL", "http://localhost:11434"),
            ollama_model=_env("RIQ_OLLAMA_MODEL", "llama3.1"),
            chunk_chars=int(_env("RIQ_CHUNK_CHARS", "700")),
            chunk_overlap_chars=int(_env("RIQ_CHUNK_OVERLAP_CHARS", "100")),
            top_k=int(_env("RIQ_TOP_K", "5")),
            faithfulness_threshold=float(_env("RIQ_FAITHFULNESS_THRESHOLD", "0.5")),
            abstain_coverage=float(_env("RIQ_ABSTAIN_COVERAGE", "0.05")),
            memory_turns=int(_env("RIQ_MEMORY_TURNS", "6")),
            api_key=_env("RIQ_API_KEY"),
            max_upload_mb=int(_env("RIQ_MAX_UPLOAD_MB", "40")),
        )
