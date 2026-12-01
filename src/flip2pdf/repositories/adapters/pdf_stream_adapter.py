"""Lazy constant-memory PDF page streaming adapter with DecompressionBomb zoom guard."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pymupdf

from flip2pdf.domain.exceptions import SourceAdapterError
from flip2pdf.repositories.interfaces import StreamPageAsset

_PM: Any = pymupdf


def compute_safe_zoom(
    width_pt: float, height_pt: float, dpi: int = 180, max_px: int = 2200
) -> float:
    """Clamp PDF rasterization zoom so oversized pages never trigger DecompressionBomb."""
    max_dim = max(1.0, width_pt, height_pt)
    return min(float(dpi) / 72.0, float(max_px) / max_dim)


def _render_single_pdf_page(pdf_path: Path, page_idx: int, dpi: int, max_px: int) -> bytes:
    doc = _PM.open(pdf_path)
    try:
        page = doc[page_idx]
        zoom = compute_safe_zoom(
            float(page.rect.width),
            float(page.rect.height),
            dpi=dpi,
            max_px=max_px,
        )
        pix = page.get_pixmap(matrix=_PM.Matrix(zoom, zoom), alpha=False)
        return bytes(pix.tobytes("png"))
    finally:
        doc.close()


class PdfStreamAdapter:
    """Streams rasterized PDF pages lazily one at a time without loading all pages in RAM."""

    def __init__(self, dpi: int = 180, max_dim_px: int = 2200) -> None:
        self._dpi = dpi
        self._max_dim_px = max_dim_px

    async def stream_pages(self, source: str) -> AsyncIterator[StreamPageAsset]:
        """Yield one StreamPageAsset per PDF page lazily."""
        pdf_path = Path(source)
        if not pdf_path.is_file():
            raise SourceAdapterError(f"PDF file not found: {source}")

        doc = _PM.open(pdf_path)
        page_count = int(doc.page_count)
        doc.close()

        for idx in range(page_count):
            png_bytes = await asyncio.to_thread(
                _render_single_pdf_page,
                pdf_path,
                idx,
                self._dpi,
                self._max_dim_px,
            )
            yield StreamPageAsset(page_number=idx + 1, image_bytes=png_bytes)
