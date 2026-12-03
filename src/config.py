from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- LLM ---------------------------------------------------------------
    anthropic_api_key: str = ""
    llm_model: str = "claude-haiku-5-5"  # cheapest current model; use claude-sonnet-5-5 for better quality

    # --- Agent -------------------------------------------------------------
    max_sub_questions: int = 3  # planner output size
    max_tool_calls: int = 6  # tool calls the model may make per gathering round
    always_search_documents: bool = True  # search your documents even if the model picks only the web
    fetch_top_pages: int = 1  # pages fetched after each web search (0 = snippets only)
    evidence_chars: int = 1200  # max characters of each evidence item shown to the LLM
    max_evidence_retries: int = 1  # extra gathering rounds when the evidence is insufficient
    max_answer_retries: int = 1  # extra answer attempts when the citation check fails
    max_uncited_ratio: float = 0.25  # tolerated share of claim lines without a citation
    selector_max_tokens: int = 800
    judge_max_tokens: int = 600
    writer_max_tokens: int = 3000
    reports_dir: Path = ROOT_DIR / "reports"  # generated markdown reports

    # --- RAG ---------------------------------------------------------------
    data_dir: Path = ROOT_DIR / "data" / "pdfs"  # source documents
    table_name: str = "document_chunks"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384  # must match embedding_model
    embedding_use_gpu: bool = True  # falls back to CPU automatically if no CUDA
    embedding_batch_size: int = 64
    chunk_size: int = 1200  # target chars per chunk (whole sentences are never cut)
    chunk_overlap: int = 200  # chars of trailing whole sentences repeated in the next chunk
    top_k: int = 4

    # --- Hybrid retrieval + reranking --------------------------------------
    enable_hybrid: bool = True  # semantic (pgvector) + BM25, fused with RRF
    enable_rerank: bool = True  # cross-encoder rerank of the fused candidates
    candidate_k: int = 20  # candidates taken from each retriever / sent to the reranker
    rrf_k: int = 60  # RRF constant (60 is the standard value)
    # "BAAI/bge-reranker-base" (1 GB, fastest) or "BAAI/bge-reranker-v2-m3" (2.3 GB,
    # multilingual, more accurate). "BAAI/bge-reranker-v2-m3-int8" is a 0.6 GB CPU-friendly variant.
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_batch_size: int = 16

    # --- Postgres (pgvector) -----------------------------------------------
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "postgres"
    postgres_password: str = ""
    postgres_db: str = "postgres"

    @property
    def pg_conninfo(self) -> dict:
        return {
            "host": self.postgres_host,
            "port": self.postgres_port,
            "user": self.postgres_user,
            "password": self.postgres_password,
            "dbname": self.postgres_db,
        }

    # --- Web search --------------------------------------------------------
    web_max_results: int = 5

    # --- API ---------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # --- Observability -----------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = False
    # Langfuse tracing is enabled automatically when both keys are set.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"  # or your self-hosted URL


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()