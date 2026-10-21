"""Runtime configuration (environment variables prefixed ``AEVEX_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # .env files are read from the repository root and backend/ (whichever directory the server starts in)
    model_config = SettingsConfigDict(env_prefix="AEVEX_", env_file=(BACKEND_ROOT.parent / ".env", BACKEND_ROOT / ".env", ".env"),
                                      extra="ignore")

    env: Literal["development", "production", "test"] = "development"
    data_dir: Path = BACKEND_ROOT / "var"
    models_dir: Path = BACKEND_ROOT / "models"
    datasets_dir: Path = BACKEND_ROOT.parent / "datasets"  # local, licensed character datasets (never in git)
    # Test-fixture base models/adapters validate infrastructure only; renders ignore them unless enabled
    allow_test_fixture_models: bool = False

    # Google Gemini image models ("Nano Banana") for generative de-aging references (external service; opt-in per request)
    gemini_api_key: str | None = None
    gemini_image_model: str = "gemini-nano-banana-2.1"
    gemini_fast_image_model: str = "gemini-3.1-flash-lite-image"
    gemini_api_base: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_timeout_s: float = 120.0
    gemini_max_parallel: int = 4

    database_url: str = ""  # default: sqlite file under data_dir
    redis_url: str = "redis://localhost:6379/0"
    job_backend: Literal["celery", "thread"] = "thread"

    storage_backend: Literal["local", "s3"] = "local"
    s3_bucket: str = "aevex"
    s3_endpoint_url: str | None = None
    s3_region: str = "us-east-1"
    s3_access_key: str | None = None
    s3_secret_key: str | None = None
    s3_sse: str | None = "AES256"

    # Security
    auth_mode: Literal["dev", "token"] = "dev"
    secret_key: str = "dev-insecure-secret-change-me"
    # base64 32-byte key encrypting data keys for sensitive objects; generated into data_dir in dev
    master_key: str | None = None
    signed_url_ttl_s: int = 3600
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"])

    # Media limits
    max_upload_bytes: int = 20 * 1024**3
    max_duration_s: float = 4 * 3600
    max_dimension: int = 8192
    proxy_long_side: int = 1920
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    # Vision
    max_faces: int = 4
    camera_vertical_fov_deg: float = 63.0
    mediapipe_delegate: Literal["cpu", "gpu"] = "cpu"
    onnx_providers: list[str] = Field(default_factory=lambda: ["CPUExecutionProvider"])

    # Retention
    default_retention_days: int = 365
    backup_retention_days: int = 30

    # Isolated inference services, e.g. {"trainer": "http://localhost:8101"}
    inference_services: dict[str, str] = Field(default_factory=dict)

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.data_dir / 'aevex.db'}"

    @property
    def storage_dir(self) -> Path:
        return self.data_dir / "storage"

    @property
    def scratch_dir(self) -> Path:
        return self.data_dir / "scratch"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.scratch_dir.mkdir(parents=True, exist_ok=True)
    return s
