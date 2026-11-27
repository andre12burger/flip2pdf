"""Source adapter registry and resolution helper."""

from flip2pdf.adapters.anyflip import AnyFlipAdapter
from flip2pdf.adapters.base import SourceAdapter
from flip2pdf.adapters.fliphtml5 import FlipHtml5Adapter
from flip2pdf.adapters.folder import FolderAdapter
from flip2pdf.adapters.har_adapter import HarAdapter
from flip2pdf.adapters.pdf_adapter import PdfAdapter
from flip2pdf.adapters.saved_html import SavedHtmlAdapter
from flip2pdf.models import SourceSpec

ADAPTERS: list[SourceAdapter] = [
    AnyFlipAdapter(),
    FlipHtml5Adapter(),
    SavedHtmlAdapter(),
    HarAdapter(),
    PdfAdapter(),
    FolderAdapter(),
]


def resolve_source(source: str) -> SourceSpec:
    """Find the first matching adapter and resolve the source."""
    for adapter in ADAPTERS:
        if adapter.can_handle(source):
            return adapter.resolve(source)
    raise ValueError(
        f"Unsupported source: {source!r}. Expected an AnyFlip URL, saved .html, .har, .pdf, or image folder."
    )
