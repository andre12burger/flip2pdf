"""Unit tests for PageClassifier covering all 5 classes and StripMode decisions."""

from flip2pdf.domain.ir import PageClass, StripMode
from flip2pdf.services.page_classifier import PageTextSignals, classify_page


def test_classify_image_only() -> None:
    signals = PageTextSignals(
        total_words=0,
        clean_word_ratio_pct=0.0,
        dbnet_box_count=45,
        dbnet_box_recall_pct=0.0,
        has_full_page_scan=True,
    )
    page_class, strip_mode = classify_page(signals)
    assert page_class == PageClass.IMAGE_ONLY
    assert strip_mode == StripMode.NONE


def test_classify_vector_clean() -> None:
    signals = PageTextSignals(
        total_words=520,
        clean_word_ratio_pct=98.5,
        dbnet_box_count=55,
        dbnet_box_recall_pct=99.2,
        invisible_text_ops=0,
        visible_text_ops=120,
    )
    page_class, strip_mode = classify_page(signals)
    assert page_class == PageClass.VECTOR_CLEAN
    assert strip_mode == StripMode.NONE


def test_classify_hybrid_gaps() -> None:
    signals = PageTextSignals(
        total_words=380,
        clean_word_ratio_pct=97.0,
        dbnet_box_count=70,
        dbnet_box_recall_pct=84.0,
        invisible_text_ops=0,
        visible_text_ops=90,
    )
    page_class, strip_mode = classify_page(signals)
    assert page_class == PageClass.HYBRID_GAPS
    assert strip_mode == StripMode.NONE


def test_classify_ocr_healthy() -> None:
    signals = PageTextSignals(
        total_words=440,
        clean_word_ratio_pct=97.5,
        dbnet_box_count=60,
        dbnet_box_recall_pct=98.3,
        invisible_text_ops=440,
        visible_text_ops=0,
        has_full_page_scan=True,
    )
    page_class, strip_mode = classify_page(signals)
    assert page_class == PageClass.OCR_HEALTHY
    assert strip_mode == StripMode.NONE


def test_classify_ocr_broken_0tr_corrupted_cmap() -> None:
    """Scanned pages like ESK_p06 have 0 Tr text ops + corrupted CMap glyphs -> ALL_TEXT."""
    signals = PageTextSignals(
        total_words=939,
        clean_word_ratio_pct=42.0,
        dbnet_box_count=145,
        dbnet_box_recall_pct=99.8,
        invisible_text_ops=0,
        visible_text_ops=168,
        has_full_page_scan=True,
        corrupted_glyph_ratio_pct=35.0,
    )
    page_class, strip_mode = classify_page(signals)
    assert page_class == PageClass.OCR_BROKEN
    assert strip_mode == StripMode.ALL_TEXT


def test_classify_vector_broken_cmap_without_scan_never_strips_0tr() -> None:
    """Pure vector PDFs (no scan image) with combining/garbled ToUnicode must NEVER erase 0 Tr."""
    signals = PageTextSignals(
        total_words=724,
        clean_word_ratio_pct=91.6,
        dbnet_box_count=120,
        dbnet_box_recall_pct=99.0,
        invisible_text_ops=0,
        visible_text_ops=130,
        has_full_page_scan=False,
        corrupted_glyph_ratio_pct=0.8,
    )
    page_class, strip_mode = classify_page(signals)
    assert page_class == PageClass.VECTOR_CLEAN
    assert strip_mode == StripMode.NONE


def test_classify_ocr_broken_3tr_low_recall_uses_invisible_only() -> None:
    signals = PageTextSignals(
        total_words=280,
        clean_word_ratio_pct=96.5,
        dbnet_box_count=60,
        dbnet_box_recall_pct=88.0,
        invisible_text_ops=280,
        visible_text_ops=0,
        has_full_page_scan=True,
    )
    page_class, strip_mode = classify_page(signals)
    assert page_class == PageClass.OCR_BROKEN
    assert strip_mode == StripMode.INVISIBLE_ONLY
