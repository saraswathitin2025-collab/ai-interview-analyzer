"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for analysis pipelines."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Whisper / faster-whisper
    whisper_model_size: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # Video sampling (every Nth frame) — trade accuracy vs CPU time
    frame_sample_interval: int = 3

    # Safety limits
    max_video_duration_sec: float = 300.0
    max_upload_mb: int = 500


@lru_cache
def get_settings() -> Settings:
    return Settings()
