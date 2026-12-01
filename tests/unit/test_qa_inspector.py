"""Offline unit tests for unified QA metrics and provenance-colored overlay PDF generation."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from flip2pdf.domain.ir import (
    BBox,
    DocumentIR,
    LayoutRegion,
    LineNode,
    PageClass,
    PageDocument,
    RegionKind,
    TextProvenance,
    WordNode,
)
from flip2pdf.services.qa_inspector import evaluate_page_metrics, generate_provenance_qa_overlay


def test_evaluate_page_metrics_and_generate_provenance_overlay(tmp_path: Path) -> None:
    src_pdf = tmp_path / "src.pdf"
    overlay_pdf = tmp_path / "overlay_qa.pdf"
    doc = pymupdf.open()
    for _ in range(2):
        doc.new_page(width=612, height=792)
    doc.save(str(src_pdf))
    doc.close()

    p1 = PageDocument(
        page_number=1,
        width_pt=612.0,
        height_pt=792.0,
        classification=PageClass.HYBRID_GAPS,
        regions=(
            LayoutRegion(
                region_id="r0",
                kind=RegionKind.BODY,
                reading_order=0,
                bbox=BBox(x0=40, y0=40, x1=400, y1=200),
                lines=(
                    LineNode(
                        bbox=BBox(x0=40, y0=60, x1=350, y1=80),
                        words=(
                            WordNode(
                                text="Native",
                                bbox=BBox(x0=40, y0=60, x1=100, y1=80),
                                provenance=TextProvenance.NATIVE_VECTOR,
                            ),
                            WordNode(
                                text="Pass1",
                                bbox=BBox(x0=110, y0=60, x1=170, y1=80),
                                confidence=0.95,
                                provenance=TextProvenance.OCR_PASS1,
                            ),
                            WordNode(
                                text="+10",
                                bbox=BBox(x0=180, y0=60, x1=220, y1=80),
                                confidence=0.92,
                                provenance=TextProvenance.OCR_RESCUE,
                            ),
                            WordNode(
                                text="Aligned",
                                bbox=BBox(x0=230, y0=60, x1=310, y1=80),
                                confidence=1.0,
                                provenance=TextProvenance.REFERENCE_ALIGNED,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    dbnet_p1 = (
        BBox(x0=40, y0=60, x1=310, y1=80),
        BBox(x0=40, y0=120, x1=140, y1=140),  # Uncovered miss
    )
    m1 = evaluate_page_metrics(p1, dbnet_p1)
    assert m1.dbnet_box_count == 2
    assert m1.dbnet_box_recall_pct == 50.0
    assert m1.rescue_words_added == 1
    assert m1.residual_uncovered_boxes == 1

    p1_eval = p1.model_copy(update={"metrics": m1})
    p2_eval = PageDocument(
        page_number=2,
        width_pt=612.0,
        height_pt=792.0,
        classification=PageClass.VECTOR_CLEAN,
    )
    doc_ir = DocumentIR(source_id="qa_test", pages=(p1_eval, p2_eval))

    out_path = generate_provenance_qa_overlay(
        src_pdf,
        doc_ir,
        overlay_pdf,
        uncovered_by_page={1: (dbnet_p1[1],)},
    )
    assert out_path.is_file()

    chk = pymupdf.open(out_path)
    assert chk.page_count == 2
    banner_txt = chk[0].get_text("text")
    assert "Page 1" in banner_txt
    assert "DBNet Recall: 50.0%" in banner_txt
    assert "#0" in banner_txt
    chk.close()
