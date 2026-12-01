"""Core data models for flip2pdf."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(slots=True)
class PageAsset:
    """Represents a single page image or PDF page to be processed."""

    index: int
    url: Optional[str] = None
    local_path: Optional[Path] = None
    raw_bytes: Optional[bytes] = None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class SourceSpec:
    """Resolved source metadata returned by an adapter."""

    adapter_name: str
    title: str
    pages: list[PageAsset]
    author: str = ""
    warnings: list[str] = field(default_factory=list)
    page_texts: dict[int, str] = field(
        default_factory=dict
    )  # Optional original text per page (1-based)


@dataclass(slots=True)
class OcrWord:
    """Single recognized word with pixel bounding box."""

    text: str
    x: float
    y: float
    w: float
    h: float


@dataclass(slots=True)
class OcrLine:
    """Single recognized line of text with pixel bounding box and optional word boxes."""

    text: str
    x: float
    y: float
    w: float
    h: float
    words: list[OcrWord] = field(default_factory=list)


@dataclass(slots=True)
class BuildConfig:
    """Configuration for building a searchable PDF."""

    quality: int = 92
    ocr_engine: str = "auto"  # "auto" | "winrt" | "rapidocr" | "none"
    ocr_lang: str = "auto"  # BCP-47 tag (e.g. "en-US"); "auto" prefers en-US when installed
    ocr_target_height: int = 2400
    max_concurrency: int = 6
    target_width_pt: float = 612.0
    use_reference_text: bool = True


@dataclass(slots=True)
class BuildReport:
    """Summary of a completed PDF build."""

    output_path: str
    adapter: str
    total_pages: int
    failed_pages: list[int]
    total_lines: int
    avg_lines_per_page: float
    elapsed_seconds: float
    size_mb: float
    ocr_language: str = ""
    reference_text_pages: int = 0
    corrected_words: int = 0
    warnings: list[str] = field(default_factory=list)
