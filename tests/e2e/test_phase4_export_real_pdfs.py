"""End-to-end Phase 4 test: Repair -> Export (JSON/MD/HTML/XML + assets) on real pages."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from flip2pdf.config.settings import Flip2PdfSettings
from flip2pdf.main import build_container
from flip2pdf.services.table_reconstructor import enrich_document_tables

EXPERIMENTS_PDF_DIR = Path(r"d:\Program_boy\Github\DnD5e\experiments\pdfs")

pytestmark = pytest.mark.e2e


@pytest.mark.asyncio
@pytest.mark.skipif(
    not EXPERIMENTS_PDF_DIR.is_dir(),
    reason="Real experimental DnD5e PDFs directory not present.",
)
async def test_phase4_repair_and_export_all_formats_on_real_esk_and_dosi(tmp_path: Path) -> None:
    """Repair ESK p6 & DOSI p6, reconstruct tables, reflow paragraphs, and validate 4 formats."""
    container = build_container(Flip2PdfSettings(use_directml=True, ocr_concurrency=1))

    # 1. ESK p6 (English, broken CMap + modifier table)
    esk_src = tmp_path / "esk_p6_src.pdf"
    with pymupdf.open(EXPERIMENTS_PDF_DIR / "ESK.pdf") as esk_doc:
        w = pymupdf.open()
        w.insert_pdf(esk_doc, from_page=5, to_page=5)
        w.save(str(esk_src), deflate=True)
        w.close()

    esk_repaired = tmp_path / "esk_p6_repaired.pdf"
    esk_ir = tmp_path / "esk_p6.ir.json"
    await container.repair_service.repair_pdf(
        src_pdf=esk_src,
        dst_pdf=esk_repaired,
        language="en",
        save_ir_path=esk_ir,
    )
    esk_out = tmp_path / "export_esk"
    esk_rep = await container.export_service.export_from_path(
        input_path=esk_ir,
        output_dir=esk_out,
        formats=("json", "markdown", "html", "xml"),
        extract_assets=True,
        pdf_source=esk_src,
        reflow=True,
    )

    esk_json = json.loads(Path(esk_rep.outputs["json"]).read_text(encoding="utf-8"))
    esk_md = Path(esk_rep.outputs["markdown"]).read_text(encoding="utf-8")
    esk_html = Path(esk_rep.outputs["html"]).read_text(encoding="utf-8")
    esk_xml_root = ET.fromstring(Path(esk_rep.outputs["xml"]).read_text(encoding="utf-8"))

    assert esk_json["metadata"]["page_count"] == 1
    assert esk_xml_root.tag == "document"
    assert "<table>" in esk_html
    assert "|" in esk_md and "-5" in esk_md and "+10" in esk_md

    # Print sample table for inspection when run with -s
    print("\n--- ESK_p06 EXPORTED MARKDOWN SAMPLE ---")
    for line in esk_md.splitlines():
        if "|" in line:
            print(line)

    # 2. DOSI p6 (PT-BR, hyphenated prose + figure/illustration)
    dosi_src = tmp_path / "dosi_p6_src.pdf"
    with pymupdf.open(EXPERIMENTS_PDF_DIR / "DOSI_PTBR.pdf") as dosi_doc:
        w = pymupdf.open()
        w.insert_pdf(dosi_doc, from_page=5, to_page=5)
        w.save(str(dosi_src), deflate=True)
        w.close()

    dosi_repaired = tmp_path / "dosi_p6_repaired.pdf"
    dosi_ir = tmp_path / "dosi_p6.ir.json"
    await container.repair_service.repair_pdf(
        src_pdf=dosi_src,
        dst_pdf=dosi_repaired,
        language="pt-BR",
        save_ir_path=dosi_ir,
    )
    dosi_out = tmp_path / "export_dosi"
    dosi_rep = await container.export_service.export_from_path(
        input_path=dosi_ir,
        output_dir=dosi_out,
        formats=("json", "markdown", "html", "xml"),
        extract_assets=True,
        pdf_source=dosi_src,
        reflow=True,
    )

    dosi_md = Path(dosi_rep.outputs["markdown"]).read_text(encoding="utf-8")
    dosi_html = Path(dosi_rep.outputs["html"]).read_text(encoding="utf-8")
    dosi_xml_root = ET.fromstring(Path(dosi_rep.outputs["xml"]).read_text(encoding="utf-8"))
    assert dosi_xml_root.tag == "document"
    assert "CAPÍTULO" in dosi_md or "capítulo" in dosi_md.lower()
    # Verify de-hyphenation joined "mari-" + "nheiros" -> "marinheiros"
    assert "mari-" not in dosi_md
    assert "marinheiros" in dosi_md.lower()

    if dosi_rep.assets_extracted > 0:
        assert "<figure>" in dosi_html
        assets_dir = dosi_out / "assets"
        pngs = list(assets_dir.glob("*.png"))
        assert len(pngs) == dosi_rep.assets_extracted
        with Image.open(pngs[0]) as im:
            assert im.width >= 20 and im.height >= 20

    # Reference enrich_document_tables keeps import cleanly used
    assert enrich_document_tables is not None

    print("\n--- DOSI_p06 REFLOWED PT-BR SAMPLE ---")
    print(dosi_md[:900])
