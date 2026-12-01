"""Strongly-typed async repository Protocols decoupling domain services from I/O."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.domain.ir import BBox, DocumentIR, LayoutRegion, LineNode


class StreamPageAsset(BaseModel):
    """Streaming page payload yielded lazily by PageSourceAdapter implementations."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(..., ge=1)
    image_bytes: bytes | None = None
    source_url: str | None = None
    local_path: Path | None = None
    reference_text: str | None = None


class EmissionReport(BaseModel):
    """Summary returned by SurgicalPdfEmitter after writing a PDF."""

    model_config = ConfigDict(frozen=True)

    output_path: str
    pages_processed: int = Field(..., ge=0)
    pages_stripped: int = Field(..., ge=0)
    words_injected: int = Field(..., ge=0)
    unique_glyphs: int = Field(..., ge=0)
    shared_type0_fonts: int = Field(..., ge=0)
    images_lossless: bool
    output_size_kb: float = Field(..., ge=0.0)


@runtime_checkable
class TextDetector(Protocol):
    """Async text-polygon detector (e.g., DBNet via DirectML ONNX)."""

    async def detect(self, image_rgb: NDArray[np.uint8]) -> tuple[BBox, ...]:
        """Detect visual text line boxes in pixel coordinates."""


@runtime_checkable
class TextRecognizer(Protocol):
    """Async text recognizer returning line and word nodes with confidence scores."""

    async def recognize(
        self,
        image_rgb: NDArray[np.uint8],
        language: str = "en",
    ) -> tuple[LineNode, ...]:
        """Recognize text lines and word bounding boxes from an RGB image."""


@runtime_checkable
class LayoutAnalyzer(Protocol):
    """Async semantic layout analyzer returning typed LayoutRegion containers."""

    async def analyze(self, image_rgb: NDArray[np.uint8]) -> tuple[LayoutRegion, ...]:
        """Segment a page image into semantic regions (title, body, sidebar, table, etc.)."""


@runtime_checkable
class PageSourceAdapter(Protocol):
    """Async streaming page adapter yielding one page at a time with constant memory."""

    def stream_pages(self, source: str) -> AsyncIterator[StreamPageAsset]:
        """Lazily yield StreamPageAsset items from a PDF, folder, HAR, HTML, or flipbook URL."""


@runtime_checkable
class PdfEmitter(Protocol):
    """Async surgical PDF emitter applying DocumentIR without rasterizing images."""

    async def emit(
        self,
        src_pdf: Path,
        dst_pdf: Path,
        document: DocumentIR,
    ) -> EmissionReport:
        """Emit an updated PDF with lossless images and aligned invisible Unicode text."""


@runtime_checkable
class DocumentExporter(Protocol):
    """Async structured exporter transforming DocumentIR into Markdown/HTML/JSON/XML."""

    async def export(self, document: DocumentIR, output_path: Path) -> Path:
        """Serialize a DocumentIR into the target structured document format."""
