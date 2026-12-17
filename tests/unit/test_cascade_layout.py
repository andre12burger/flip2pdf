"""Unit tests for 2-column line splitting, 4-point quad extraction/scaling, and table cells."""

from __future__ import annotations

import numpy as np

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    RegionKind,
    SuppressionReason,
    TextProvenance,
    WordNode,
)
from flip2pdf.domain.policies import is_corrupted_native_token
from flip2pdf.repositories.ocr.crop_preprocessor import (
    PreprocessedCrop,
    compute_quad_angle_deg,
    order_quad_points,
    preprocess_rescue_quad,
)
from flip2pdf.repositories.ocr.onnx_recognizer import _poly_to_quad
from flip2pdf.services.cascade_ocr import (
    _apply_legacy_ocr_figure_soft_delete,
    _assign_lines_to_regions,
    _extract_table_cells,
    _group_words_into_lines,
    _is_valid_ocr_word,
    _scale_word,
)
from flip2pdf.services.promotion_gate import evaluate_promotion_gate
from flip2pdf.services.spatial_merger import merge_words_by_provenance


def _word(text: str, x0: float, y0: float, x1: float, y1: float) -> WordNode:
    return WordNode(
        text=text,
        bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
        confidence=0.95,
        provenance=TextProvenance.OCR_PASS1,
    )


def test_group_words_into_lines_splits_two_columns() -> None:
    words = [
        _word("Left", 50.0, 100.0, 80.0, 110.0),
        _word("column", 84.0, 100.0, 125.0, 110.0),
        _word("Right", 320.0, 100.0, 355.0, 110.0),
        _word("column", 360.0, 100.0, 405.0, 110.0),
    ]
    lines = _group_words_into_lines(words)
    assert len(lines) == 2
    assert lines[0].text == "Left column"
    assert lines[1].text == "Right column"


def test_poly_to_quad_and_scale_word() -> None:
    poly = [[10.0, 20.0], [110.0, 15.0], [112.0, 35.0], [12.0, 40.0]]
    quad = _poly_to_quad(poly)
    assert quad == ((10.0, 20.0), (110.0, 15.0), (112.0, 35.0), (12.0, 40.0))

    wd = _word("Angled", 10.0, 15.0, 112.0, 40.0).model_copy(update={"quad": quad})
    scaled = _scale_word(wd, 0.5, 0.5)
    assert scaled.quad == ((5.0, 10.0), (55.0, 7.5), (56.0, 17.5), (6.0, 20.0))


def test_extract_table_cells_and_attach_to_table_region() -> None:
    words = [
        _word("d6", 40.0, 100.0, 55.0, 110.0),
        _word("Trait", 90.0, 100.0, 130.0, 110.0),
        _word("1", 40.0, 120.0, 48.0, 130.0),
        _word("Bold", 90.0, 120.0, 120.0, 130.0),
        _word("hero", 124.0, 120.0, 152.0, 130.0),
    ]
    lines = _group_words_into_lines(words)
    cells = _extract_table_cells(lines)
    assert cells == (("d6", "Trait"), ("1", "Bold hero"))

    table_reg = LayoutRegion(
        region_id="tbl_0",
        kind=RegionKind.TABLE,
        reading_order=0,
        bbox=BBox(x0=30.0, y0=90.0, x1=200.0, y1=150.0),
    )
    out = _assign_lines_to_regions(lines, [table_reg], 600.0, 800.0)
    assert len(out) == 1
    assert out[0].table_cells == (("d6", "Trait"), ("1", "Bold hero"))


def test_is_corrupted_native_token_precision() -> None:
    # Real garbled native OCR tokens must be flagged
    assert is_corrupted_native_token("SdàILIIA") is True
    assert is_corrupted_native_token("TEk") is True
    assert is_corrupted_native_token("&X/DRAGONS") is True
    assert is_corrupted_native_token("word\ufffd") is True

    # Clean English/Portuguese prose, TOC dot-leaders, acronyms, and CamelCase must NOT be flagged
    for clean in (
        "Preface..........4",
        "D&D",
        "NPCs",
        "PCs",
        "DMs",
        "McDonalds",
        "iPhone",
        "PhD",
        "d20",
        "DRAGÕES",
        "Tempestade",
        "Beholders:",
    ):
        assert is_corrupted_native_token(clean) is False, clean


def test_merge_words_native_ios_dedup_blocks_edge_leaks() -> None:
    native_digit = WordNode(
        text="1",
        bbox=BBox(x0=100.0, y0=100.0, x1=108.0, y1=112.0),
        confidence=None,
        provenance=TextProvenance.NATIVE_VECTOR,
    )
    # Ghost rescue overlapping 35% of narrow native digit (blocked at 0.25)
    ghost_rescue = WordNode(
        text="1",
        bbox=BBox(x0=105.0, y0=100.0, x1=120.0, y1=112.0),
        confidence=0.92,
        provenance=TextProvenance.OCR_RESCUE,
    )
    merged = merge_words_by_provenance(
        [native_digit],
        [],
        [ghost_rescue],
        ios_dedup_threshold=0.50,
        native_ios_dedup_threshold=0.25,
    )
    assert len(merged) == 1
    assert merged[0].provenance == TextProvenance.NATIVE_VECTOR


def test_preprocessed_crop_maps_quad_to_page() -> None:
    crop = PreprocessedCrop(
        crop_x0=300,
        crop_y0=100,
        crop_x1=500,
        crop_y1=160,
        scale_x=2.0,
        scale_y=2.0,
        inverted=False,
        width=400,
        height=120,
    )
    mapped = crop.map_quad_to_page(((20.0, 10.0), (120.0, 10.0), (120.0, 50.0), (20.0, 50.0)))
    assert mapped == ((310.0, 105.0), (360.0, 105.0), (360.0, 125.0), (310.0, 125.0))


def test_ocr_noise_gate() -> None:
    noisy_m = _word("M", 10.0, 10.0, 20.0, 25.0).model_copy(
        update={"confidence": 0.41, "provenance": TextProvenance.OCR_RESCUE}
    )
    clean_a = _word("A", 10.0, 10.0, 20.0, 25.0).model_copy(update={"confidence": 0.92})
    assert _is_valid_ocr_word(noisy_m) is False
    assert _is_valid_ocr_word(clean_a) is True


def test_perspective_warp_tilted_quad_and_inverse_mapping() -> None:
    img = np.full((300, 400, 3), 210, dtype=np.uint8)
    # 8-degree tilted quad
    tilted_quad = ((80.0, 120.0), (260.0, 95.0), (265.0, 130.0), (85.0, 155.0))
    ordered = order_quad_points(np.array(tilted_quad, dtype=np.float32))
    assert abs(compute_quad_angle_deg(ordered)) > 5.0

    warped, meta = preprocess_rescue_quad(img, tilted_quad)
    assert warped.ndim == 3 and warped.shape[2] == 3
    assert meta.inv_matrix is not None

    mapped_box = meta.map_to_page(10.0, 5.0, float(meta.width - 10), float(meta.height - 5))
    assert 60.0 <= mapped_box.x0 <= 100.0
    assert 240.0 <= mapped_box.x1 <= 290.0


def test_legacy_ocr_figure_soft_delete_preserves_visible_text() -> None:
    inv_stray = _word("'rir", 50.0, 50.0, 75.0, 65.0).model_copy(
        update={"provenance": TextProvenance.NATIVE_VECTOR, "render_mode": 3}
    )
    vis_label = _word("A1", 120.0, 120.0, 138.0, 135.0).model_copy(
        update={"provenance": TextProvenance.NATIVE_VECTOR, "render_mode": 0}
    )
    fig_reg = LayoutRegion(
        region_id="fig_0",
        kind=RegionKind.FIGURE,
        reading_order=0,
        bbox=BBox(x0=10.0, y0=10.0, x1=300.0, y1=300.0),
        lines=(
            LineNode(
                words=(inv_stray, vis_label),
                bbox=BBox(x0=50.0, y0=50.0, x1=138.0, y1=135.0),
            ),
        ),
    )
    out = _apply_legacy_ocr_figure_soft_delete([fig_reg], dbnet_boxes_pt=())
    words = out[0].lines[0].words
    assert words[0].suppressed_reason == SuppressionReason.LEGACY_OCR_IN_FIGURE
    assert words[1].suppressed_reason is None


def test_promotion_gate_checks_pages_and_text(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pymupdf

    orig = tmp_path / "orig.pdf"
    proc = tmp_path / "proc.pdf"
    d1 = pymupdf.open()
    p1 = d1.new_page()
    p1.insert_text((72, 72), "Hello world from D&D 5e control plane!")
    d1.save(orig)
    d1.close()

    d2 = pymupdf.open()
    p2 = d2.new_page()
    p2.insert_text((72, 72), "Hello world from D&D 5e control plane!")
    d2.save(proc)
    d2.close()

    ok = evaluate_promotion_gate(orig, proc)
    assert ok.passed is True
    assert ok.page_count_in == 1 and ok.page_count_out == 1

    # Empty processed PDF must fail text retention
    d3 = pymupdf.open()
    d3.new_page()
    d3.save(proc)
    d3.close()
    bad = evaluate_promotion_gate(orig, proc)
    assert bad.passed is False
    assert any(r.startswith("text_retention_low") for r in bad.reasons)
