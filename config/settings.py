from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    llm_model: str = "phi"

    # FAISS & storage
    faiss_index_path: str = "./storage/faiss_index/index.faiss"
    metadata_dir: str = "./storage/metadata"
    query_log_path: str = "./logging_config/query_log.jsonl"

    # Retrieval
    top_k: int = 5
    min_similarity: float = 0.40
    embed_batch_size: int = 16

    # Upload limits
    max_file_size_mb: int = 50
    allowed_extensions: list[str] = [".pdf", ".docx", ".txt"]

    # Feature flags
    hybrid_search: bool = False
    reranking_enabled: bool = False

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Embedding dimension for nomic-embed-text
    embedding_dim: int = 768

    # LangSmith tracing
    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_api_key: str = ""
    langsmith_project: str = "TraceRAG"

    @property
    def faiss_index_path_obj(self) -> Path:
        return Path(self.faiss_index_path)

    @property
    def metadata_dir_obj(self) -> Path:
        return Path(self.metadata_dir)


settings = Settings()
