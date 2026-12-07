"""Unit tests for the on-demand PDF & DocumentIR HITL review service."""

from __future__ import annotations

import gzip
from pathlib import Path

import pymupdf
import pytest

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
)
from flip2pdf.services.review_service import ReviewWorkspaceService


def _make_sample_pdf(path: Path, text: str = "Arcane Bolt 2d6") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text((40, 80), text, fontsize=14)
    doc.save(path)
    doc.close()


def _make_sample_ir_gz(pdf_path: Path) -> Path:
    ir = DocumentIR(
        source_id="test_doc",
        source_path=str(pdf_path),
        language="en",
        pages=(
            PageDocument(
                page_number=1,
                width_pt=400.0,
                height_pt=600.0,
                classification=PageClass.HYBRID_GAPS,
                strip_mode=StripMode.NONE,
                metrics=PageMetrics(
                    dbnet_box_count=3,
                    dbnet_box_recall_pct=100.0,
                    clean_word_ratio_pct=96.5,
                    rescue_words_added=1,
                    residual_uncovered_boxes=0,
                ),
                regions=(
                    LayoutRegion(
                        region_id="r0",
                        kind=RegionKind.BODY,
                        reading_order=0,
                        bbox=BBox(x0=35.0, y0=60.0, x1=220.0, y1=95.0),
                        lines=(
                            LineNode(
                                bbox=BBox(x0=40.0, y0=65.0, x1=210.0, y1=90.0),
                                words=(
                                    WordNode(
                                        text="Arcane",
                                        bbox=BBox(x0=40.0, y0=65.0, x1=95.0, y1=90.0),
                                        confidence=0.98,
                                        provenance=TextProvenance.OCR_PASS1,
                                    ),
                                    WordNode(
                                        text="Bolt",
                                        bbox=BBox(x0=102.0, y0=65.0, x1=145.0, y1=90.0),
                                        confidence=0.72,
                                        provenance=TextProvenance.OCR_RESCUE,
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    ir_path = Path(f"{pdf_path.with_suffix('')}.ir.json.gz")
    ir_path.write_bytes(gzip.compress(ir.model_dump_json().encode("utf-8")))
    return ir_path


def test_review_service_tree_ir_overlay_chars_and_persistence(tmp_path: Path) -> None:
    out_root = tmp_path / "out"
    orig_root = tmp_path / "orig"
    pdf_with_ir = out_root / "EN" / "book_a.pdf"
    pdf_raw = out_root / "PT-BR" / "book_b.pdf"
    _make_sample_pdf(pdf_with_ir, "Arcane Bolt")
    _make_sample_ir_gz(pdf_with_ir)
    _make_sample_pdf(pdf_raw, "Bola de Fogo")
    _make_sample_pdf(orig_root / "EN" / "book_a.pdf", "Original Arcane Bolt")

    svc = ReviewWorkspaceService(out_root, compare_dir=orig_root)

    tree = svc.build_file_tree()
    assert tree["counts"]["total"] == 2
    assert tree["counts"]["with_ir"] == 1

    info_ir = svc.get_document_info("EN/book_a.pdf")
    assert info_ir["has_ir"] is True
    assert info_ir["has_compare"] is True
    assert info_ir["page_count"] == 1
    assert info_ir["pages"][0]["repaired"] is True
    assert info_ir["pages"][0]["low_conf_count"] == 1

    overlay_ir = svc.get_page_overlay("EN/book_a.pdf", 1, include_chars=True)
    assert overlay_ir["has_ir"] is True
    assert len(overlay_ir["regions"]) == 1
    assert [w["text"] for w in overlay_ir["words"]] == ["Arcane", "Bolt"]
    assert len(overlay_ir["chars"]) >= 10

    overlay_native = svc.get_page_overlay("PT-BR/book_b.pdf", 1, include_chars=False)
    assert overlay_native["has_ir"] is False
    assert overlay_native["classification"] == "native_pdf"
    assert any(w["text"] == "Bola" for w in overlay_native["words"])
    assert overlay_native["chars"] == []

    png_bytes = svc.render_page_png("EN/book_a.pdf", 1, dpi=96)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert list(out_root.rglob("*.png")) == []

    saved = svc.save_review("EN/book_a.pdf", "approved", notes="Verified page 1")
    assert saved["review"]["status"] == "approved"
    assert svc.build_file_tree()["counts"]["approved"] == 1

    edit_res = svc.save_word_edit(
        "EN/book_a.pdf", 1, "w1", original_text="Bolt", corrected_text="Firebolt"
    )
    assert edit_res["word_edits"]["1:w1"]["corrected"] == "Firebolt"

    with pytest.raises(ValueError):
        svc.get_document_info("../outside.pdf")
