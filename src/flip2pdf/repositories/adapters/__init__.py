"""Resilient streaming page source adapters for flip2pdf v2."""

from flip2pdf.repositories.adapters.anyflip_adapter import (
    AnyFlipStreamAdapter,
    FlipbookMetadata,
    parse_flipbook_config,
)
from flip2pdf.repositories.adapters.fliphtml5_adapter import FlipHtml5StreamAdapter
from flip2pdf.repositories.adapters.har_adapter import HarStreamAdapter
from flip2pdf.repositories.adapters.http_fetcher import ResilientHttpFetcher
from flip2pdf.repositories.adapters.local_dir_adapter import LocalDirStreamAdapter
from flip2pdf.repositories.adapters.pdf_stream_adapter import (
    PdfStreamAdapter,
    compute_safe_zoom,
)
from flip2pdf.repositories.adapters.saved_html_adapter import SavedHtmlStreamAdapter

__all__ = [
    "AnyFlipStreamAdapter",
    "FlipHtml5StreamAdapter",
    "FlipbookMetadata",
    "HarStreamAdapter",
    "LocalDirStreamAdapter",
    "PdfStreamAdapter",
    "ResilientHttpFetcher",
    "SavedHtmlStreamAdapter",
    "compute_safe_zoom",
    "parse_flipbook_config",
]
