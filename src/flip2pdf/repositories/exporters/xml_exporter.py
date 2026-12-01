"""Well-formed UTF-8 XML exporter built exclusively via xml.etree.ElementTree."""

from __future__ import annotations

import asyncio
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from flip2pdf.domain.ir import DocumentIR, RegionKind
from flip2pdf.repositories.exporters.json_exporter import _atomic_write_text
from flip2pdf.services.table_reconstructor import reconstruct_table_cells
from flip2pdf.services.text_flow import reflow_region_paragraphs

# XML 1.0 forbids C0 control characters except \t (0x09), \n (0x0A), \r (0x0D) and BOM/FFFE/FFFF.
_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def strip_illegal_xml_chars(text: str) -> str:
    """Remove characters illegal in XML 1.0 so ElementTree output always parses cleanly."""
    return _ILLEGAL_XML_RE.sub("", text)


def render_xml(document: DocumentIR, reflow: bool = True) -> str:
    """Render DocumentIR into well-formed indented UTF-8 XML via ElementTree."""
    root = ET.Element("document", attrib={"schema_version": str(document.schema_version)})
    meta_el = ET.SubElement(root, "metadata")
    ET.SubElement(meta_el, "source_id").text = strip_illegal_xml_chars(document.source_id)
    ET.SubElement(meta_el, "title").text = strip_illegal_xml_chars(document.title)
    ET.SubElement(meta_el, "language").text = strip_illegal_xml_chars(document.language)
    ET.SubElement(meta_el, "page_count").text = str(len(document.pages))

    pages_el = ET.SubElement(root, "pages")
    for pg in document.pages:
        pg_el = ET.SubElement(
            pages_el,
            "page",
            attrib={
                "number": str(pg.page_number),
                "classification": strip_illegal_xml_chars(pg.classification.value),
            },
        )
        for reg in sorted(pg.regions, key=lambda r: r.reading_order):
            reg_el = ET.SubElement(
                pg_el,
                "region",
                attrib={
                    "id": strip_illegal_xml_chars(reg.region_id),
                    "kind": strip_illegal_xml_chars(reg.kind.value),
                    "reading_order": str(reg.reading_order),
                },
            )
            paragraphs = reflow_region_paragraphs(
                reg, language=document.language, enable_reflow=reflow
            )
            if reg.kind == RegionKind.TABLE:
                grid = reconstruct_table_cells(reg)
                tbl_el = ET.SubElement(reg_el, "table")
                for row in grid:
                    row_el = ET.SubElement(tbl_el, "row")
                    for cell in row:
                        ET.SubElement(row_el, "cell").text = strip_illegal_xml_chars(cell)
            elif reg.kind == RegionKind.FIGURE:
                fig_attrs = {"src": strip_illegal_xml_chars(reg.asset_path or "")}
                fig_el = ET.SubElement(reg_el, "figure", attrib=fig_attrs)
                if paragraphs:
                    fig_el.text = strip_illegal_xml_chars(" ".join(paragraphs))
            else:
                for p in paragraphs:
                    ET.SubElement(reg_el, "paragraph").text = strip_illegal_xml_chars(p)

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + xml_body + "\n"


class XmlDocumentExporter:
    """Exports DocumentIR to well-formed XML via ElementTree."""

    def __init__(self, reflow: bool = True) -> None:
        self._reflow = reflow

    def export_sync(self, document: DocumentIR, output_path: Path) -> Path:
        """Synchronously serialize and atomically write XML output."""
        _atomic_write_text(output_path, render_xml(document, reflow=self._reflow))
        return output_path

    async def export(self, document: DocumentIR, output_path: Path) -> Path:
        """Asynchronously export DocumentIR as XML."""
        return await asyncio.to_thread(self.export_sync, document, output_path)
