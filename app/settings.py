from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:5173",
        ]
    )

    work_dir: Path = Path("/tmp/xaudio")
    max_upload_mb: int = Field(default=2048, ge=1)
    process_timeout_seconds: int = Field(default=7200, ge=1)

    deepfilter_command: str = "deepFilter"
    deepfilter_model: str = "DeepFilterNet3"
    deepfilter_concurrency: int = Field(default=2, ge=1)
    deepfilter_threads_per_job: int = Field(default=6, ge=1)

    ffmpeg_command: str = "ffmpeg"
    ffprobe_command: str = "ffprobe"
    ffmpeg_concurrency: int = Field(default=2, ge=1)
    ffmpeg_threads_per_job: int = Field(default=2, ge=1)

    max_inflight_requests: int = Field(default=10, ge=1)

    processing_sample_rate: int = Field(default=48_000, ge=8_000)
    denoise_mono_mixdown: bool = True
    output_format: str = "wav"

    target_loudness_lufs: float = Field(default=-18.0, ge=-70.0, le=-5.0)
    true_peak_dbtp: float = Field(default=-1.5, ge=-9.0, le=0.0)
    loudness_range_lu: float = Field(default=11.0, ge=1.0, le=50.0)

    compressor_threshold_db: float = Field(default=-18.0, ge=-60.0, le=0.0)
    compressor_ratio: float = Field(default=3.0, ge=1.0, le=20.0)
    compressor_attack_ms: float = Field(default=20.0, ge=0.01, le=2_000.0)
    compressor_release_ms: float = Field(default=250.0, ge=0.01, le=9_000.0)

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, value: str) -> str:
        normalized = value.strip().lower().lstrip(".")
        if normalized == "wave":
            normalized = "wav"
        if normalized != "wav":
            raise ValueError("Only WAV output is supported")
        return normalized

    @model_validator(mode="after")
    def validate_concurrency(self) -> "Settings":
        minimum_slots = max(
            self.deepfilter_concurrency,
            self.ffmpeg_concurrency,
        )
        if self.max_inflight_requests < minimum_slots:
            raise ValueError(
                "max_inflight_requests must be greater than or equal to "
                "the processing concurrency"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
