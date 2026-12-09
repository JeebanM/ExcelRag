"""Application configuration loaded securely from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"
VALID_GOOGLE_AUTH_MODES = {"oauth", "service_account", "local"}


class Settings(BaseSettings):
    """Typed application configuration."""

    app_name: str = Field(default="ExcelRAG", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    cors_origins_raw: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )
    frontend_url: str = Field(default="http://localhost:5173", alias="FRONTEND_URL")

    database_url: str = Field(
        default="postgresql+psycopg://excelrag:excelrag_dev_password@localhost:5433/excelrag",
        alias="DATABASE_URL",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="", alias="GEMINI_MODEL")
    gemini_fallback_model: str = Field(
        default="gemini-3.5-flash-lite", alias="GEMINI_FALLBACK_MODEL"
    )
    gemini_fallback_enabled: bool = Field(
        default=True, alias="GEMINI_FALLBACK_ENABLED"
    )
    gemini_timeout_seconds: float = Field(
        default=60.0,
        gt=0.0,
        le=300.0,
        validation_alias=AliasChoices("GEMINI_TIMEOUT", "GEMINI_TIMEOUT_SECONDS"),
    )
    gemini_max_retries: int = Field(
        default=3, ge=1, le=10, alias="GEMINI_MAX_RETRIES"
    )
    gemini_initial_backoff_seconds: float = Field(
        default=2.0,
        gt=0.0,
        le=60.0,
        validation_alias=AliasChoices(
            "GEMINI_INITIAL_BACKOFF", "GEMINI_INITIAL_BACKOFF_SECONDS"
        ),
    )
    gemini_max_backoff_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        validation_alias=AliasChoices(
            "GEMINI_MAX_BACKOFF", "GEMINI_MAX_BACKOFF_SECONDS"
        ),
    )
    circuit_breaker_failure_threshold: int = Field(
        default=3, ge=1, le=20, alias="CIRCUIT_BREAKER_FAILURE_THRESHOLD"
    )
    circuit_breaker_recovery_seconds: int = Field(
        default=60, ge=5, le=3600, alias="CIRCUIT_BREAKER_RECOVERY_SECONDS"
    )

    expected_year: int = Field(default=2026, alias="EXPECTED_YEAR")
    allowed_years_raw: str = Field(default="", alias="ALLOWED_YEARS")

    google_auth_mode: str = Field(default="oauth", alias="GOOGLE_AUTH_MODE")
    google_service_account_file: str = Field(
        default="", alias="GOOGLE_SERVICE_ACCOUNT_FILE"
    )
    google_oauth_client_secrets_file: str = Field(
        default="credentials/oauth-client.json",
        alias="GOOGLE_OAUTH_CLIENT_SECRETS_FILE",
    )
    google_oauth_token_file: str = Field(
        default="credentials/google_oauth_token.json",
        alias="GOOGLE_OAUTH_TOKEN_FILE",
    )
    google_oauth_redirect_uri: str = Field(
        default="http://localhost:8000/api/drive/oauth/callback",
        alias="GOOGLE_OAUTH_REDIRECT_URI",
    )
    google_drive_folder_id: str = Field(default="", alias="GOOGLE_DRIVE_FOLDER_ID")

    local_excel_dir: str = Field(default="data/excel_2026", alias="LOCAL_EXCEL_DIR")

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    @field_validator("google_auth_mode")
    @classmethod
    def validate_google_auth_mode(cls, value: str) -> str:
        """Ensure GOOGLE_AUTH_MODE is one of oauth, service_account, or local."""
        normalized = value.strip().lower()
        if normalized not in VALID_GOOGLE_AUTH_MODES:
            raise ValueError(
                f"Invalid GOOGLE_AUTH_MODE '{value}'. "
                f"Allowed values: {sorted(VALID_GOOGLE_AUTH_MODES)}."
            )
        return normalized

    @property
    def allowed_years(self) -> list[int] | None:
        """Parse ALLOWED_YEARS ('*' -> None unrestricted, comma list -> ints, blank -> [expected_year])."""
        raw = self.allowed_years_raw.strip()
        if not raw:
            return [self.expected_year]
        if raw in {"*", "all", "ANY", "any"}:
            return None
        years: list[int] = []
        for token in raw.split(","):
            cleaned = token.strip()
            if cleaned.isdigit():
                years.append(int(cleaned))
        return sorted(set(years)) or [self.expected_year]

    @property
    def cors_origins(self) -> List[str]:
        """Parse comma-separated CORS origins."""
        return [
            origin.strip()
            for origin in self.cors_origins_raw.split(",")
            if origin.strip()
        ]

    @property
    def resolved_local_excel_dir(self) -> Path:
        """Resolve local Excel folder relative to project root."""
        path = Path(self.local_excel_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def resolve_project_path(self, raw_path: str) -> Path | None:
        """Resolve a configured file path relative to project root if non-empty."""
        cleaned = raw_path.strip()
        if not cleaned:
            return None
        path = Path(cleaned)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def resolve_credential_path(
        self, raw_path: str, *, for_write: bool = False
    ) -> Path | None:
        """Resolve a credential/token path, supporting both backend/ and repo root."""
        cleaned = raw_path.strip()
        if not cleaned:
            return None
        path = Path(cleaned)
        if path.is_absolute():
            return path

        backend_candidate = BACKEND_ROOT / path
        root_candidate = PROJECT_ROOT / path

        if for_write:
            if root_candidate.exists():
                return root_candidate
            if backend_candidate.exists() or backend_candidate.parent.exists():
                return backend_candidate
            return backend_candidate if cleaned.startswith("credentials") else root_candidate

        if backend_candidate.exists():
            return backend_candidate
        if root_candidate.exists():
            return root_candidate
        return backend_candidate if cleaned.startswith("credentials") else root_candidate


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
