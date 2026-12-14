
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "AI Chat Assistant API"
    app_version: str = "0.1.0"
    environment: str = "development"

    api_prefix: str = "/api/v1"
    frontend_origin: str = "http://localhost:5173"

    groq_api_key: str | None = None
    groq_vision_model: str = Field(
        default="qwen/qwen3.8-27b",
        min_length=1,
    )
    groq_max_completion_tokens: int = Field(
        default=4096,
        ge=1,
        le=65536,
    )
    groq_default_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    groq_temperature_override: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
    )
    document_embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        min_length=1,
    )
    document_embedding_dimensions: Literal[384] = 384
    document_chunk_size: int = Field(
        default=400,
        ge=50,
        le=512,
        description="Maximum FastEmbed tokenizer tokens in each document chunk.",
    )
    document_chunk_overlap: int = Field(
        default=50,
        ge=0,
        le=200,
        description="Maximum overlapping FastEmbed tokenizer tokens per chunk.",
    )
    document_retrieval_limit: int = Field(default=5, ge=1, le=10)
    document_max_context_characters: int = Field(
        default=12000,
        ge=1000,
        le=40000,
    )
    database_url: str

    jwt_secret_key: str
    jwt_access_token_expire_minutes: int = 30

    google_client_id: str | None = None
    google_client_secret: str | None = None
    google_redirect_uri: str = "http://localhost:8000/api/v1/auth/google/callback"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_document_chunking(self) -> "Settings":
        if self.document_chunk_overlap >= self.document_chunk_size:
            raise ValueError(
                "DOCUMENT_CHUNK_OVERLAP must be smaller than "
                "DOCUMENT_CHUNK_SIZE."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
