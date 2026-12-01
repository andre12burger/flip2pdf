"""Surgical PDF manipulation primitives (GlyphlessFont, text stripping, emitter)."""

from flip2pdf.repositories.pdf.glyphless_font import (
    GLYPHLESS_FONT_RESOURCE_NAME,
    SharedGlyphlessFontBuilder,
    build_minimal_glyphless_ttf,
)
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions, OptimizeReport, PdfOptimizer
from flip2pdf.repositories.pdf.surgical_emitter import SurgicalPdfEmitter, vis_to_raw_tm
from flip2pdf.repositories.pdf.text_stripper import (
    StripResult,
    collect_image_hashes,
    inspect_page_tr_modes,
    strip_page_text,
)

__all__ = [
    "GLYPHLESS_FONT_RESOURCE_NAME",
    "OptimizeOptions",
    "OptimizeReport",
    "PdfOptimizer",
    "SharedGlyphlessFontBuilder",
    "StripResult",
    "SurgicalPdfEmitter",
    "build_minimal_glyphless_ttf",
    "collect_image_hashes",
    "inspect_page_tr_modes",
    "strip_page_text",
    "vis_to_raw_tm",
]
