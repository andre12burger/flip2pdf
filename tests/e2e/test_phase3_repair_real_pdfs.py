"""End-to-end tests for Phase 3 PdfRepairService + PdfOptimizer on real DnD5e pages."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from flip2pdf.config.settings import Flip2PdfSettings
from flip2pdf.domain.ir import PageClass, StripMode, load_document_ir
from flip2pdf.main import build_container
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions

EXPERIMENTS_PDF_DIR = Path(r"d:\Program_boy\Github\DnD5e\experiments\pdfs")

pytestmark = pytest.mark.e2e


@pytest.mark.asyncio
@pytest.mark.skipif(
    not EXPERIMENTS_PDF_DIR.is_dir(),
    reason="Real experimental DnD5e PDFs directory not present.",
)
async def test_phase3_repair_and_optimize_real_esk_and_dosi_pages(tmp_path: Path) -> None:
    """Repair ESK p6 (broken 0 Tr CMap) + DOSI p6 (existing 3 Tr) + optimize losslessly."""
    src_2p = tmp_path / "real_2p_src.pdf"
    dst_2p = tmp_path / "real_2p_repaired_opt.pdf"
    ir_2p = tmp_path / "real_2p.ir.json"

    writer = pymupdf.open()
    esk = pymupdf.open(EXPERIMENTS_PDF_DIR / "ESK.pdf")
    dosi = pymupdf.open(EXPERIMENTS_PDF_DIR / "DOSI_PTBR.pdf")
    writer.insert_pdf(esk, from_page=5, to_page=5)
    writer.insert_pdf(dosi, from_page=5, to_page=5)
    writer.save(str(src_2p), deflate=True)
    writer.close()
    esk.close()
    dosi.close()

    container = build_container(Flip2PdfSettings(use_directml=True, ocr_concurrency=1))
    # Page 1 is ESK (EN), page 2 is DOSI (PT-BR); repair p1 with en, p2 with pt-BR cleanly,
    # or test full 2-page repair pass using latin/pt-BR + verify ESK & DOSI individually:
    rep_esk = await container.repair_service.repair_pdf(
        src_pdf=src_2p,
        dst_pdf=tmp_path / "esk_only.pdf",
        language="en",
        page_indices=[0],
        deep_check=True,
        optimize=True,
        optimize_options=OptimizeOptions(
            deduplicate_images=True, linearize=True, generate_toc=True
        ),
        save_ir_path=ir_2p,
    )
    assert rep_esk.pages[0].classification == PageClass.OCR_BROKEN
    assert rep_esk.pages[0].strip_mode == StripMode.ALL_TEXT
    assert rep_esk.question_marks_after == 0
    assert rep_esk.images_lossless is True
    assert rep_esk.optimize_report is not None and rep_esk.optimize_report.linearized is True
    assert len(load_document_ir(ir_2p).pages) == 1

    chk_esk = pymupdf.open(tmp_path / "esk_only.pdf")
    esk_txt = chk_esk[0].get_text("text")
    chk_esk.close()
    assert "+10" in esk_txt
    assert "-5" in esk_txt

    rep_dosi = await container.repair_service.repair_pdf(
        src_pdf=src_2p,
        dst_pdf=dst_2p,
        language="pt-BR",
        page_indices=[1],
        deep_check=True,
        optimize=True,
        optimize_options=OptimizeOptions(deduplicate_images=True, linearize=True),
    )
    assert rep_dosi.question_marks_after == 0
    assert rep_dosi.images_lossless is True

    chk_dosi = pymupdf.open(dst_2p)
    dosi_txt = chk_dosi[1].get_text("text")
    dosi_words = chk_dosi[1].get_text("words")
    chk_dosi.close()
    assert "CAPÍTULO" in dosi_txt or "capítulo" in dosi_txt.lower()
    # Zero duplication on DOSI p6
    assert 100 <= len(dosi_words) <= 450
