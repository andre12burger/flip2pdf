"""12-factor configuration settings and stderr-only JSON structured logging."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Literal

import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Flip2PdfSettings(BaseSettings):
    """Runtime settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_prefix="FLIP2PDF_",
        env_file=".env",
        extra="ignore",
    )

    ocr_provider: Literal["auto", "winrt", "rapidocr", "latin_onnx"] = "auto"
    layout_backend: Literal["auto", "rapid_layout", "heuristic"] = "auto"
    device: Literal["auto", "cuda", "dml", "cpu"] = "auto"
    use_directml: bool = True
    rescue_ios_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    rescue_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    clean_word_ratio_threshold: float = Field(default=95.0, ge=0.0, le=100.0)
    min_crop_height_px: int = Field(default=56, ge=32, le=256)
    queue_maxsize: int = Field(default=8, ge=1, le=64)
    ocr_concurrency: int = Field(default=1, ge=1, le=8)
    fetch_concurrency: int = Field(default=6, ge=1, le=32)
    max_image_dpi: int = Field(default=300, ge=72, le=1200)
    glossary_path: Path | None = None
    cache_dir: Path = Path(".flip2pdf_cache")
    log_level: str = "INFO"


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog JSON output strictly on stderr (never stdout)."""
    level_num = getattr(logging, log_level.upper(), logging.INFO)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level_num),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=False,
    )
