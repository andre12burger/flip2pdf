"""End-to-end tests running Phase 2 CascadeOcrService + SurgicalPdfEmitter on real pages."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pikepdf
import pymupdf
import pytest
from PIL import Image

from flip2pdf.domain.ir import (
    DocumentIR,
    PageClass,
    StripMode,
    load_document_ir,
    save_document_ir,
)
from flip2pdf.repositories.ocr.dbnet_detector import DbNetTextDetector
from flip2pdf.repositories.ocr.layout_analyzer import RapidLayoutAnalyzer
from flip2pdf.repositories.ocr.onnx_recognizer import OnnxLatinTextRecognizer
from flip2pdf.repositories.pdf.surgical_emitter import SurgicalPdfEmitter
from flip2pdf.repositories.pdf.text_stripper import collect_image_hashes
from flip2pdf.services.cascade_ocr import CascadeOcrService
from flip2pdf.services.qa_inspector import generate_provenance_qa_overlay
from flip2pdf.services.text_postprocessor import postprocess_spelling

EXPERIMENTS_PDF_DIR = Path(r"d:\Program_boy\Github\DnD5e\experiments\pdfs")

pytestmark = pytest.mark.e2e


@pytest.mark.asyncio
@pytest.mark.skipif(
    not EXPERIMENTS_PDF_DIR.is_dir(),
    reason="Real experimental DnD5e PDFs directory not present.",
)
async def test_phase2_cascade_real_pages_end_to_end(tmp_path: Path) -> None:
    """Validate CascadeOcrService + SurgicalPdfEmitter + QA Overlay on the 4 benchmark pages."""
    targets = [
        (EXPERIMENTS_PDF_DIR / "LK.pdf", 7, "en", StripMode.NONE),
        (EXPERIMENTS_PDF_DIR / "ESK.pdf", 5, "en", StripMode.ALL_TEXT),
        (EXPERIMENTS_PDF_DIR / "LK.pdf", 8, "en", StripMode.NONE),
        (EXPERIMENTS_PDF_DIR / "DOSI_PTBR.pdf", 5, "pt-BR", StripMode.INVISIBLE_ONLY),
    ]

    detector = DbNetTextDetector(use_directml=True)
    layout = RapidLayoutAnalyzer(use_directml=True, fallback_on_error=True)
    onnx_rec = OnnxLatinTextRecognizer(use_directml=True)
    service = CascadeOcrService(
        detector=detector,
        layout_analyzer=layout,
        primary_recognizer=onnx_rec,
        rescue_recognizer=onnx_rec,
    )

    combined_src = tmp_path / "real_4_pages_src.pdf"
    combined_dst = tmp_path / "real_4_pages_v2.pdf"
    overlay_dst = tmp_path / "real_4_pages_qa.pdf"
    ir_path = tmp_path / "real_4_pages.ir.json"

    src_writer = pymupdf.open()
    page_docs = []
    uncovered_by_page = {}

    for seq_idx, (pdf_path, page_idx, lang, strip_mode) in enumerate(targets, start=1):
        doc = pymupdf.open(pdf_path)
        src_writer.insert_pdf(doc, from_page=page_idx, to_page=page_idx)
        page = doc[page_idx]
        max_dim = max(float(page.rect.width), float(page.rect.height))
        zoom = min(180.0 / 72.0, 2200.0 / max_dim)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        img_rgb = np.array(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))

        res = await service.process_page(
            image_rgb=img_rgb,
            page_number=seq_idx,
            width_pt=float(page.rect.width),
            height_pt=float(page.rect.height),
            language=lang,
            page_class=PageClass.OCR_BROKEN
            if strip_mode != StripMode.NONE
            else PageClass.IMAGE_ONLY,
            strip_mode=strip_mode,
        )
        post_page, _ = postprocess_spelling(res.page, language=lang)
        page_docs.append(post_page)
        uncovered_by_page[seq_idx] = res.uncovered_boxes
        doc.close()

    src_writer.save(str(combined_src), deflate=True)
    src_writer.close()

    doc_ir = DocumentIR(source_id="real_4_pages", title="Phase 2 E2E", pages=tuple(page_docs))
    save_document_ir(doc_ir, ir_path)
    reloaded = load_document_ir(ir_path)
    assert len(reloaded.pages) == 4

    with pikepdf.open(combined_src) as pk_before:
        before_hashes = [collect_image_hashes(pg.get("/Resources")) for pg in pk_before.pages]

    report = await SurgicalPdfEmitter().emit(combined_src, combined_dst, reloaded)
    assert report.pages_processed == 4
    assert report.shared_type0_fonts == 1
    assert report.images_lossless is True

    with pikepdf.open(combined_dst) as pk_after:
        after_hashes = [collect_image_hashes(pg.get("/Resources")) for pg in pk_after.pages]
        assert after_hashes == before_hashes

    chk = pymupdf.open(combined_dst)
    assert chk[0].get_text("text").count("?") == 0
    assert chk[3].get_text("text").count("?") == 0
    assert "CAPÍTULO" in chk[3].get_text("text")
    assert all(pg.metrics.dbnet_box_recall_pct >= 85.0 for pg in reloaded.pages)
    chk.close()

    qa_path = generate_provenance_qa_overlay(
        combined_dst,
        reloaded,
        overlay_dst,
        uncovered_by_page=uncovered_by_page,
    )
    assert qa_path.is_file()
