"""Canonical immutable Document Intermediate Representation (IR)."""

from __future__ import annotations

import os
import tempfile
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class TextProvenance(StrEnum):
    """Origin of a recognized or extracted text unit."""

    NATIVE_VECTOR = "native_vector"
    OCR_PASS1 = "ocr_pass1"
    OCR_RESCUE = "ocr_rescue"
    REFERENCE_ALIGNED = "reference_aligned"


class RegionKind(StrEnum):
    """Semantic layout block type used for reading order and structured export."""

    HEADER = "header"
    TITLE = "title"
    SECTION_HEADING = "section_heading"
    BODY = "body"
    SIDEBAR = "sidebar"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    FOOTER = "footer"
    UNKNOWN = "unknown"


class PageClass(StrEnum):
    """Per-page surgical processing classification."""

    VECTOR_CLEAN = "vector_clean"
    OCR_HEALTHY = "ocr_healthy"
    OCR_BROKEN = "ocr_broken"
    HYBRID_GAPS = "hybrid_gaps"
    IMAGE_ONLY = "image_only"


class StripMode(StrEnum):
    """Surgical text-operator stripping mode before reinjecting invisible text."""

    NONE = "none"
    INVISIBLE_ONLY = "invisible_only"
    ALL_TEXT = "all_text"


class SuppressionReason(StrEnum):
    """Explicit soft-delete reason preserved for HITL review."""

    LEGACY_OCR_IN_FIGURE = "legacy_ocr_in_figure"
    DUPLICATE_OVER_NATIVE = "duplicate_over_native"
    MANUAL_REVIEW_HIDE = "manual_review_hide"


class BBox(BaseModel):
    """Axis-aligned bounding box in PDF points or page pixels."""

    model_config = ConfigDict(frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        """Return non-negative box width."""
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        """Return non-negative box height."""
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        """Return bounding box area."""
        return self.width * self.height


class WordNode(BaseModel):
    """Single token with exact geometry, angle, confidence, and provenance."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(..., min_length=1)
    bbox: BBox
    quad: tuple[tuple[float, float], ...] | None = None
    angle_deg: float = 0.0
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    provenance: TextProvenance
    render_mode: int | None = None
    suppressed_reason: SuppressionReason | None = None


class LineNode(BaseModel):
    """Ordered sequence of words forming a visual text line."""

    model_config = ConfigDict(frozen=True)

    words: tuple[WordNode, ...]
    bbox: BBox
    angle_deg: float = 0.0

    @property
    def text(self) -> str:
        """Join word tokens with single spaces."""
        return " ".join(word.text for word in self.words)


class LayoutRegion(BaseModel):
    """Semantic layout container ordered by macro reading flow."""

    model_config = ConfigDict(frozen=True)

    region_id: str
    kind: RegionKind = RegionKind.UNKNOWN
    reading_order: int = Field(..., ge=0)
    bbox: BBox
    lines: tuple[LineNode, ...] = ()
    table_cells: tuple[tuple[str, ...], ...] | None = None
    asset_path: str | None = None


class PageMetrics(BaseModel):
    """Objective quality metrics measured by DBNet and text cleanliness checks."""

    model_config = ConfigDict(frozen=True)

    dbnet_box_count: int = Field(default=0, ge=0)
    dbnet_box_recall_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    clean_word_ratio_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    rescue_words_added: int = Field(default=0, ge=0)
    residual_uncovered_boxes: int = Field(default=0, ge=0)


class PageDocument(BaseModel):
    """Canonical representation of a single page independent of output format."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(..., ge=1)
    width_pt: float = Field(..., gt=0.0)
    height_pt: float = Field(..., gt=0.0)
    rotation_deg: int = 0
    classification: PageClass
    strip_mode: StripMode = StripMode.NONE
    regions: tuple[LayoutRegion, ...] = ()
    dbnet_boxes_pt: tuple[BBox, ...] = ()
    metrics: PageMetrics = Field(default_factory=PageMetrics)


class DocumentIR(BaseModel):
    """Full document intermediate representation saved alongside processed PDFs."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = 2
    source_id: str
    source_sha256: str | None = None
    title: str = ""
    language: str = "en"
    pages: tuple[PageDocument, ...] = ()


def save_document_ir(doc: DocumentIR, path: Path) -> None:
    """Atomically write a DocumentIR to disk as UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = doc.model_dump_json(indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=".ir_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_document_ir(path: Path) -> DocumentIR:
    """Load and validate a DocumentIR JSON artifact from disk."""
    raw = path.read_text(encoding="utf-8")
    return DocumentIR.model_validate_json(raw)
