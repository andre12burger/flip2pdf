"""Pure per-page classifier driving surgical PDF text-layer operations."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.domain.ir import PageClass, StripMode
from flip2pdf.domain.policies import decide_strip_mode


class PageTextSignals(BaseModel):
    """Observed textual, render-mode, and DBNet recall signals for a single page."""

    model_config = ConfigDict(frozen=True)

    total_words: int = Field(..., ge=0)
    clean_word_ratio_pct: float = Field(..., ge=0.0, le=100.0)
    dbnet_box_count: int = Field(default=0, ge=0)
    dbnet_box_recall_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    invisible_text_ops: int = Field(default=0, ge=0)
    visible_text_ops: int = Field(default=0, ge=0)
    has_full_page_scan: bool = False
    corrupted_glyph_ratio_pct: float = Field(default=0.0, ge=0.0, le=100.0)


def classify_page(
    signals: PageTextSignals,
    clean_word_threshold: float = 95.0,
    vector_recall_threshold: float = 98.0,
    ocr_recall_threshold: float = 97.0,
    corrupted_glyph_threshold: float = 5.0,
    severe_ocr_clean_threshold: float = 70.0,
) -> tuple[PageClass, StripMode]:
    """Classify a PDF page into one of five surgical classes and determine its strip mode."""
    if signals.total_words == 0:
        return PageClass.IMAGE_ONLY, StripMode.NONE

    total_ops = signals.invisible_text_ops + signals.visible_text_ops
    is_predominantly_invisible = (
        total_ops > 0 and (signals.invisible_text_ops / float(total_ops)) >= 0.80
    )

    is_severely_corrupted = (
        signals.corrupted_glyph_ratio_pct >= corrupted_glyph_threshold
        or signals.clean_word_ratio_pct < severe_ocr_clean_threshold
    )
    if is_severely_corrupted:
        if not is_predominantly_invisible and (
            not signals.has_full_page_scan
            or signals.corrupted_glyph_ratio_pct < corrupted_glyph_threshold
        ):
            # Visible text (0 Tr) without corrupted glyphs (e.g. TOC dot-leaders or statblocks):
            # keep visible vector glyphs untouched (never strip 0 Tr).
            return PageClass.VECTOR_CLEAN, StripMode.NONE
        page_class = PageClass.OCR_BROKEN
        strip_mode = decide_strip_mode(
            page_class,
            invisible_ops=signals.invisible_text_ops,
            visible_ops=signals.visible_text_ops,
            has_full_page_scan=signals.has_full_page_scan,
        )
        return page_class, strip_mode

    if is_predominantly_invisible:
        if (
            signals.clean_word_ratio_pct >= clean_word_threshold
            and signals.dbnet_box_recall_pct >= ocr_recall_threshold
        ):
            return PageClass.OCR_HEALTHY, StripMode.NONE
        # Existing invisible OCR is readable (e.g. proper nouns / domain terms lowered clean ratio);
        # preserve existing words with StripMode.NONE and only rescue uncovered gaps.
        return PageClass.HYBRID_GAPS, StripMode.NONE

    if signals.clean_word_ratio_pct < clean_word_threshold:
        return PageClass.VECTOR_CLEAN, StripMode.NONE

    if signals.dbnet_box_recall_pct >= vector_recall_threshold:
        return PageClass.VECTOR_CLEAN, StripMode.NONE
    return PageClass.HYBRID_GAPS, StripMode.NONE
