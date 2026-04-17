from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str
    openai_embedding_model: str = "text-embedding-3-small"

    # Qdrant local defaults (docker-compose exposes 6333 HTTP / 6334 gRPC).
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "marketing_rag"
    rag_top_k: int = 3
    rag_score_threshold: float = 0.45

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }


settings = Settings()  # pyright: ignore[reportCallIssue]
