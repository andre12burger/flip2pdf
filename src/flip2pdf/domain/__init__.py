"""Pure domain models, policies, and exceptions for flip2pdf v2."""

from flip2pdf.domain.exceptions import (
    BrokenCMapError,
    ExportError,
    Flip2PdfError,
    GlyphlessFontError,
    OcrBackendError,
    PdfStripError,
    SourceAdapterError,
)
from flip2pdf.domain.ir import (
    BBox,
    DocumentIR,
    LayoutRegion,
    LineNode,
    PageClass,
    PageDocument,
    PageMetrics,
    RegionKind,
    StripMode,
    TextProvenance,
    WordNode,
    load_document_ir,
    save_document_ir,
)
from flip2pdf.domain.policies import (
    RescueCandidate,
    RescueReason,
    decide_strip_mode,
    find_rescue_candidates,
)

__all__ = [
    "BBox",
    "BrokenCMapError",
    "DocumentIR",
    "ExportError",
    "Flip2PdfError",
    "GlyphlessFontError",
    "LayoutRegion",
    "LineNode",
    "OcrBackendError",
    "PageClass",
    "PageDocument",
    "PageMetrics",
    "PdfStripError",
    "RegionKind",
    "RescueCandidate",
    "RescueReason",
    "SourceAdapterError",
    "StripMode",
    "TextProvenance",
    "WordNode",
    "decide_strip_mode",
    "find_rescue_candidates",
    "load_document_ir",
    "save_document_ir",
]
