from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = None
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_gen_model: str = "gemini-3.5-flash-lite"
    database_url: str = "postgresql://clinrag:clinrag@localhost:5432/clinrag_bench"
    embedding_dim: int = Field(default=768, gt=0)
    abstention_threshold: float = Field(default=0.55, ge=0.0, le=1.0)

    def require_gemini_api_key(self) -> str:
        """Return the configured Gemini API key or raise if missing/blank."""
        if self.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY must be set in environment or .env")
        raw = self.gemini_api_key.get_secret_value().strip()
        if not raw:
            raise ValueError("GEMINI_API_KEY must be set in environment or .env")
        return raw
