from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    """Configuration loaded from environment variables and .env."""
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")
    ollama_host: str = "http://127.0.0.1:11434"
    chroma_host: str = "127.0.0.1"
    chroma_port: int = Field(default=8000, ge=1, le=65535)
    chat_model: str = "gemma3:4b"
    embedding_model: str = "nomic-embed-text"
    collection_name: str = "documents"
    data_dir: Path = Path("data")
    retrieval_top_k: int = Field(default=3, ge=1)

    @field_validator("data_dir")
    @classmethod
    def resolve_data_dir(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

def get_settings() -> Settings:
    return Settings()
