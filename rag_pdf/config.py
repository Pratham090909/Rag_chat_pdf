"""All tunable settings in one place.

Every field can be overridden by an environment variable prefixed with ``RAG_``
(for example ``RAG_FINAL_K=5``) or by a line in a ``.env`` file. The API keys are
read without the prefix: ``ANTHROPIC_API_KEY`` (Claude) and ``GROQ_API_KEY`` (Groq).
The app uses Groq (``llm_provider="groq"``, the default). Claude is used only when
``RAG_LLM_PROVIDER=claude`` is set; ``auto`` picks Claude when an Anthropic key is set.
Explicit keyword arguments win over the environment: ``Config(final_k=5)``.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        validate_assignment=True,
    )

    # credentials
    groq_api_key: SecretStr | None = Field(default=None, validation_alias="GROQ_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")

    # models
    # "groq" (default); "claude"; "auto": Claude when ANTHROPIC_API_KEY is set, else Groq
    llm_provider: Literal["auto", "claude", "groq"] = "groq"
    llm_model: str = "openai/gpt-oss-120b"  # Groq model; a claude-* name here is used for Claude
    claude_model: str = "claude-opus-5-5"
    # Claude's thinking effort: lower is faster and cheaper, higher is more careful
    claude_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)  # Groq only
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM reliability: the Groq client retries rate limits and server errors with
    # exponential backoff, honouring Retry-After
    llm_timeout: float = Field(default=60.0, gt=0)  # seconds per request
    llm_max_retries: int = Field(default=3, ge=0)

    # index cache (see index_store.py)
    cache_index: bool = True
    cache_dir: Path = Path(".rag_cache")

    # parsing and chunking
    # "text": tables only as extracted page text; "both": also append them as markdown
    table_mode: Literal["text", "both"] = "text"
    section_headers: bool = True  # prefix each chunk with its ITEM / Note heading
    table_captions: bool = True  # and with the caption of the table it starts inside
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    # retrieval
    search_k: int = Field(default=20, gt=0)  # results from each of BM25 and the vector index
    candidate_k: int = Field(default=30, gt=0)  # candidates per query that go to the reranker
    final_k: int = Field(default=8, gt=0)  # passages sent to the LLM
    bm25_weight: float = Field(default=0.5, ge=0.0)
    vector_weight: float = Field(default=0.5, ge=0.0)
    rrf_c: int = Field(default=60, ge=0)  # rank-fusion constant for the hybrid search
    rerank_fusion_c: int = Field(default=10, ge=0)  # rank-fusion constant across rewritten queries
    # weight of the first-stage search ranking in the final ranking (the reranker's is 1)
    search_rank_weight: float = Field(default=0.5, ge=0.0)
    # also rerank slices of this many characters and keep each passage's best (0 = off)
    rerank_window: int = Field(default=600, ge=0)
    rerank_window_top: int = Field(default=10, ge=0)  # only for this many search results
    expand_queries: bool = True  # rewrite the question into filing-style keywords

    # beyond plain answers (the evaluator turns both off)
    web_fallback: bool = True  # search the web when the document has no answer
    web_results: int = Field(default=5, gt=0, le=10)  # search results sent to the LLM
    web_timeout: float = Field(default=10.0, gt=0)  # seconds
    web_region: str = "us-en"  # search region, e.g. "in-en", "uk-en"
    # when neither the document nor the web answers, answer from the LLM's own knowledge
    general_fallback: bool = True
    small_talk: bool = True  # "hi", "thanks", "what can you do?" get a chat reply
    question_generation: bool = True  # "make 10 questions on ..." writes study questions
    question_passages: int = Field(default=12, gt=0)  # passages the questions are drawn from

    # evaluation
    judge_model: str | None = None  # LLM-as-judge model; defaults to llm_model

    # conversation
    max_history_turns: int = Field(default=3, ge=0)

    # logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "WARNING"
    log_format: Literal["text", "json"] = "text"

    @model_validator(mode="after")
    def _check_consistency(self) -> "Config":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.bm25_weight == 0 and self.vector_weight == 0:
            raise ValueError("bm25_weight and vector_weight cannot both be 0")
        return self

    def provider(self) -> Literal["claude", "groq"]:
        if self.llm_provider != "auto":
            return self.llm_provider
        return "claude" if self.anthropic_api_key else "groq"

    def model_name(self) -> str:
        """The model the active provider uses: ``--model claude-...`` picks a Claude model."""
        if self.provider() == "claude":
            return self.llm_model if self.llm_model.startswith("claude") else self.claude_model
        return self.llm_model

    def anthropic_api_key_value(self) -> str | None:
        return self.anthropic_api_key.get_secret_value() if self.anthropic_api_key else None

    def groq_api_key_value(self) -> str | None:
        return self.groq_api_key.get_secret_value() if self.groq_api_key else None

    def api_key(self) -> str | None:
        """The key of the active provider."""
        if self.provider() == "claude":
            return self.anthropic_api_key_value()
        return self.groq_api_key_value()
