"""Offline unit tests for JSON/Markdown/HTML/XML exporters, ExportService, and AssetExtractor."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from flip2pdf.domain.exceptions import ExportError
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
    save_document_ir,
)
from flip2pdf.repositories.exporters import (
    HtmlDocumentExporter,
    JsonDocumentExporter,
    MarkdownDocumentExporter,
    XmlDocumentExporter,
)
from flip2pdf.repositories.pdf.asset_extractor import (
    sanitize_filename_segment,
    validate_safe_output_path,
)
from flip2pdf.services.export_service import ExportService


def _mk_line(text: str, y0: float, h: float = 14.0) -> LineNode:
    bb = BBox(x0=40, y0=y0, x1=300, y1=y0 + h)
    return LineNode(
        bbox=bb,
        words=(WordNode(text=text, bbox=bb, confidence=0.99, provenance=TextProvenance.OCR_PASS1),),
    )


def _sample_doc() -> DocumentIR:
    tbl_words = (
        WordNode(
            text="Stat",
            bbox=BBox(x0=40, y0=200, x1=80, y1=214),
            confidence=0.99,
            provenance=TextProvenance.OCR_PASS1,
        ),
        WordNode(
            text="Mod",
            bbox=BBox(x0=150, y0=200, x1=190, y1=214),
            confidence=0.99,
            provenance=TextProvenance.OCR_PASS1,
        ),
        WordNode(
            text="10",
            bbox=BBox(x0=40, y0=225, x1=60, y1=239),
            confidence=0.99,
            provenance=TextProvenance.OCR_PASS1,
        ),
        WordNode(
            text="+0",
            bbox=BBox(x0=150, y0=225, x1=170, y1=239),
            confidence=0.99,
            provenance=TextProvenance.OCR_PASS1,
        ),
    )
    return DocumentIR(
        source_id="xss_and_xml_test",
        title="Guide <script>alert(1)</script> & Notes",
        language="en",
        pages=(
            PageDocument(
                page_number=1,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.IMAGE_ONLY,
                regions=(
                    LayoutRegion(
                        region_id="t0",
                        kind=RegionKind.TITLE,
                        reading_order=0,
                        bbox=BBox(x0=40, y0=40, x1=400, y1=70),
                        lines=(_mk_line("Chapter 1 <Rule>", 40),),
                    ),
                    LayoutRegion(
                        region_id="s0",
                        kind=RegionKind.SIDEBAR,
                        reading_order=1,
                        bbox=BBox(x0=40, y0=90, x1=400, y1=140),
                        lines=(_mk_line("Note & <callout>\x07\x0c", 90),),
                    ),
                    LayoutRegion(
                        region_id="tbl0",
                        kind=RegionKind.TABLE,
                        reading_order=2,
                        bbox=BBox(x0=40, y0=195, x1=250, y1=250),
                        lines=(
                            LineNode(bbox=BBox(x0=40, y0=200, x1=200, y1=240), words=tbl_words),
                        ),
                    ),
                    LayoutRegion(
                        region_id="fig0",
                        kind=RegionKind.FIGURE,
                        reading_order=3,
                        bbox=BBox(x0=40, y0=300, x1=240, y1=450),
                        lines=(_mk_line("Map 1", 455),),
                        asset_path="assets/page_0001_fig_01.png",
                    ),
                ),
            ),
        ),
    )


@pytest.mark.asyncio
async def test_all_four_exporters_hardening_and_format_validity(tmp_path: Path) -> None:
    doc = _sample_doc()

    # 1. JSON
    j_path = await JsonDocumentExporter().export(doc, tmp_path / "out.json")
    j_data = json.loads(j_path.read_text(encoding="utf-8"))
    assert j_data["metadata"]["page_count"] == 1
    assert j_data["pages"][0]["blocks"][2]["table_cells"] == [["Stat", "Mod"], ["10", "+0"]]

    # 2. Markdown
    m_path = await MarkdownDocumentExporter().export(doc, tmp_path / "out.md")
    md = m_path.read_text(encoding="utf-8")
    assert "| Stat | Mod |" in md
    assert "| 10 | +0 |" in md
    assert "> Note & <callout>" in md
    assert "![Map 1](assets/page_0001_fig_01.png)" in md

    # 3. HTML (XSS escaped!)
    h_path = await HtmlDocumentExporter().export(doc, tmp_path / "out.html")
    html_txt = h_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_txt
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_txt
    assert "<table>" in html_txt and "<aside>" in html_txt and "<figure>" in html_txt

    # 4. XML (well-formed ET.fromstring even with & < > and illegal 0x07/0x0C chars!)
    x_path = await XmlDocumentExporter().export(doc, tmp_path / "out.xml")
    xml_txt = x_path.read_text(encoding="utf-8")
    root = ET.fromstring(xml_txt)
    assert root.tag == "document"
    assert root.find(".//cell").text == "Stat"


@pytest.mark.asyncio
async def test_export_service_from_ir_json_and_path_traversal_guard(tmp_path: Path) -> None:
    doc = _sample_doc()
    ir_file = tmp_path / "sample.ir.json"
    save_document_ir(doc, ir_file)

    out_dir = tmp_path / "exports"
    rep = await ExportService().export_from_path(
        input_path=ir_file,
        output_dir=out_dir,
        formats=("json", "markdown", "html", "xml"),
    )
    assert set(rep.outputs.keys()) == {"json", "markdown", "html", "xml"}
    assert rep.tables_reconstructed == 1
    for p_str in rep.outputs.values():
        assert Path(p_str).is_file()

    # Path traversal safety
    assert sanitize_filename_segment("../../evil\\name?.pdf") == "evil_name_.pdf"
    with pytest.raises(ExportError):
        validate_safe_output_path(out_dir, out_dir / ".." / "escape.png")
