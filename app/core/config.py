from typing import List, Union
from pydantic import AnyHttpUrl, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


MIN_SECRET_KEY_LENGTH = 32

# Keys that were committed to the public repository and must never be accepted again.
PUBLISHED_SECRET_KEYS = frozenset(
    {"thesisai-super-secret-key-change-in-production-2026-secure-jwt"}
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        validate_default=True,
        # Keep the rejected SECRET_KEY value out of startup error logs.
        hide_input_in_errors=True,
    )

    PROJECT_NAME: str = "ThesisAI Backend"
    API_V1_STR: str = "/api"
    # Also turns on the API documentation pages, so keep it off on a public server.
    DEBUG: bool = False
    # Writes every SQL statement with its data to the log.
    SQL_ECHO: bool = False
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    @field_validator("DEBUG", mode="before")
    @classmethod
    def assemble_debug(cls, v: Union[str, bool]) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes", "on", "t", "debug", "development")
        return False

    # Security & Authentication
    # No default on purpose: whoever knows this key can sign a token for any account.
    SECRET_KEY: str = ""
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days

    @field_validator("SECRET_KEY")
    @classmethod
    def require_private_secret_key(cls, v: str) -> str:
        key = v.strip()
        if len(key) < MIN_SECRET_KEY_LENGTH or key in PUBLISHED_SECRET_KEYS:
            raise ValueError(
                "SECRET_KEY chưa được đặt, quá ngắn hoặc là khoá mẫu đã công khai trên GitHub. "
                "Tạo khoá mới bằng lệnh: "
                'python -c "import secrets; print(secrets.token_urlsafe(48))" '
                "rồi đặt SECRET_KEY trong file .env."
            )
        return key

    # Code a lecturer must enter to register. Empty: lecturers cannot register.
    LECTURER_INVITE_CODE: str = ""

    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000"]
    CORS_ORIGIN_REGEX: str = ""

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",")]
        elif isinstance(v, (list, str)):
            return v
        raise ValueError(v)

    # Database
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/thesisai"

    # Ollama & Local AI Models
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "qwen2.5:3b"
    EMBEDDING_MODEL: str = "bge-m3"
    # How long Ollama keeps a model in memory after a call, so the next one skips loading it.
    OLLAMA_KEEP_ALIVE: str = "15m"
    # Tests only: replace a missing embedding model with hash vectors that carry no meaning.
    ALLOW_FAKE_EMBEDDINGS: bool = False

    # Cosine similarity below which a passage does not count as evidence. Measured with bge-m3 on
    # one thesis: on-topic questions score 0.63-0.71, unrelated ones about 0.43.
    RAG_MIN_SIMILARITY: float = 0.5
    WHISPER_MODEL: str = "large-v3-turbo"

    # Storage paths & Data Lifecycle (Privacy-First)
    STORAGE_DIR: str = str(Path(__file__).resolve().parent.parent.parent / "storage")
    AUDIO_RETENTION_HOURS: int = 24
    AUTO_DELETE_RAW_DOCS: bool = True
    MAX_UPLOAD_SIZE_MB: int = 50
    MAX_AUDIO_SIZE_MB: int = 10
    MAX_PRESENTATION_AUDIO_SIZE_MB: int = 30
    LIBREOFFICE_PATH: str = ""

    @property
    def documents_dir(self) -> Path:
        p = Path(self.STORAGE_DIR) / "uploads" / "documents"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def audio_dir(self) -> Path:
        p = Path(self.STORAGE_DIR) / "uploads" / "audio"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def slides_dir(self) -> Path:
        p = Path(self.STORAGE_DIR) / "slides"
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
