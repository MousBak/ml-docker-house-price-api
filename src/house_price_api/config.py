from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Dockerized House Price Prediction API"
    app_version: str = "0.1.0"
    model_path: Path = Path("models/house_price_model.joblib")
    max_batch_size: int = Field(default=50, ge=1, le=500)
    port: int = Field(default=8001, ge=1, le=65535)
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
