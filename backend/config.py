"""
backend.config
==============
Centralized configuration via Pydantic Settings.

All settings are loaded from environment variables (or .env file).
"""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # ── App ───────────────────────────────────────────────────────────────
    APP_NAME: str = "ThermalGuard AI"
    APP_VERSION: str = "0.2.0"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"
    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    # ── Database ──────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://thermalguard:thermalguard@localhost:5432/thermalguard"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # ── Redis ─────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"

    # ── MinIO / S3 ────────────────────────────────────────────────────────
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "thermalguard"
    MINIO_SECRET_KEY: str = "thermalguard_secret"
    MINIO_BUCKET: str = "thermal-images"
    MINIO_USE_SSL: bool = False

    # ── JWT Auth ──────────────────────────────────────────────────────────
    JWT_SECRET_KEY: str = "CHANGE_ME_IN_PRODUCTION"
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # ── AI Model Paths ────────────────────────────────────────────────────
    DETECTOR_MODEL_PATH: str = "models/detector/weights/best.onnx"
    SEGMENTER_MODEL_PATH: str = "models/segmenter/weights/best.pt"
    SEVERITY_MODEL_PATH: str = "models/severity/weights/severity_rf.joblib"
    FORECASTER_MODEL_PATH: str = "models/forecaster/weights/lstm_forecaster.pt"

    # ── Inference ─────────────────────────────────────────────────────────
    INFERENCE_DEVICE: str = "cpu"  # "cpu" or "cuda"
    CONFIDENCE_THRESHOLD: float = 0.45
    SEGMENTATION_THRESHOLD: float = 0.5

    # ── Alerts ────────────────────────────────────────────────────────────
    SLACK_WEBHOOK_URL: Optional[str] = None
    EMAIL_SMTP_HOST: Optional[str] = None
    EMAIL_SMTP_PORT: int = 587
    EMAIL_FROM: Optional[str] = None

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
