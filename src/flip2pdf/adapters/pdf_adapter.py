"""Adapter for existing image-only or scanned PDFs."""

from pathlib import Path
import pymupdf
from flip2pdf.adapters.base import SourceAdapter
from flip2pdf.models import PageAsset, SourceSpec


class PdfAdapter(SourceAdapter):
    """Extracts rasterized pages from an existing PDF for OCR alignment."""

    name = "pdf"

    def can_handle(self, source: str) -> bool:
        p = Path(source)
        return p.is_file() and p.suffix.lower() == ".pdf"

    def resolve(self, source: str) -> SourceSpec:
        pdf_path = Path(source)
        doc = pymupdf.open(pdf_path)
        pages: list[PageAsset] = []
        try:
            for idx in range(doc.page_count):
                pix = doc[idx].get_pixmap(dpi=200, alpha=False)
                pages.append(PageAsset(index=idx + 1, raw_bytes=pix.tobytes("png")))
            title = (doc.metadata or {}).get("title") or pdf_path.stem
        finally:
            doc.close()

        return SourceSpec(adapter_name=self.name, title=title, pages=pages)
