from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: str = "local"
    api_title: str = "SkinWatch API"
    api_version: str = "0.1.0"
    api_debug: bool = True
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000", "http://localhost:4173"],
        validation_alias="CORS_ORIGINS",
    )

    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/skinwatch",
        validation_alias="DATABASE_URL",
    )

    jwt_secret: str = Field(default="change-me", validation_alias="JWT_SECRET")
    jwt_algorithm: str = Field(default="HS256", validation_alias="JWT_ALGORITHM")
    access_token_expire_minutes: int = Field(default=60, validation_alias="JWT_EXPIRE_MINUTES")

    minio_endpoint: str = Field(default="http://minio:9000", validation_alias="MINIO_ENDPOINT")
    minio_access_key: str = Field(default="eldercare", validation_alias="MINIO_ACCESS_KEY")
    minio_secret_key: str = Field(default="eldercaresecret", validation_alias="MINIO_SECRET_KEY")
    minio_bucket: str = Field(default="skinwatch-media", validation_alias="MINIO_BUCKET")

    llm_url: str = Field(default="http://multimodal-engine:7000/generate", validation_alias="LLM_URL")
    vlm_url: str = Field(default="http://multimodal-engine:7000/vision", validation_alias="VLM_URL")
    image_classifier_url: str | None = Field(default=None, validation_alias="IMAGE_CLASSIFIER_URL")
    whisper_url: str = Field(default="http://multimodal-engine:7000/asr", validation_alias="WHISPER_URL")
    llm_model_id: str = Field(default="skinwatch-llm", validation_alias="LLM_MODEL_ID")
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")
    embedding_model: str = Field(default="thenlper/gte-small", validation_alias="EMBEDDING_MODEL")

    rag_backend: str = Field(default="langchain", validation_alias="RAG_BACKEND")
    langchain_collection: str = Field(default="skinwatch_guidelines", validation_alias="LANGCHAIN_COLLECTION")
    langchain_top_k: int = Field(default=4, validation_alias="LANGCHAIN_TOP_K")
    langchain_llamacpp_model_path: str | None = Field(
        default=None, validation_alias="LANGCHAIN_LLAMACPP_MODEL_PATH"
    )
    langchain_llamacpp_n_ctx: int = Field(default=2048, validation_alias="LANGCHAIN_LLAMACPP_N_CTX")
    langchain_llamacpp_n_gpu_layers: int = Field(
        default=0, validation_alias="LANGCHAIN_LLAMACPP_N_GPU_LAYERS"
    )

    enable_mcp: bool = Field(default=False, validation_alias="ENABLE_MCP")
    n8n_webhook_url: str | None = Field(default=None, validation_alias="N8N_WEBHOOK_URL")

    nlu_model_path: str | None = Field(default=None, validation_alias="NLU_MODEL_PATH")
    nlu_intent_model_path: str | None = Field(default=None, validation_alias="NLU_INTENT_MODEL_PATH")
    nlu_ner_model_path: str | None = Field(default=None, validation_alias="NLU_NER_MODEL_PATH")
    nlu_remote_url: str | None = Field(default=None, validation_alias="NLU_REMOTE_URL")
    nlu_intent_confidence_threshold: float = Field(
        default=0.55, validation_alias="NLU_INTENT_CONFIDENCE_THRESHOLD"
    )
    langsmith_tracing: bool = Field(default=True, validation_alias="LANGCHAIN_TRACING_V2")
    langsmith_api_key: str | None = Field(default=None, validation_alias="LANGCHAIN_API_KEY")
    langsmith_project: str | None = Field(default="SkinWatch", validation_alias="LANGCHAIN_PROJECT")
    langsmith_endpoint: str | None = Field(default=None, validation_alias="LANGCHAIN_ENDPOINT")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
