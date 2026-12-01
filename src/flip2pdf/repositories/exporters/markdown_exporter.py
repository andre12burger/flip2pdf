"""GitHub-Flavored Markdown exporter over DocumentIR."""

from __future__ import annotations

import asyncio
from pathlib import Path

from flip2pdf.domain.ir import DocumentIR, RegionKind
from flip2pdf.repositories.exporters.json_exporter import _atomic_write_text
from flip2pdf.services.table_reconstructor import reconstruct_table_cells
from flip2pdf.services.text_flow import reflow_region_paragraphs


def _escape_md_cell(cell: str) -> str:
    return cell.replace("|", "\\|").replace("\n", " ").strip()


def _format_gfm_table(rows: tuple[tuple[str, ...], ...]) -> str:
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    norm_rows = [tuple(list(r) + [""] * (col_count - len(r))) for r in rows]
    header = "| " + " | ".join(_escape_md_cell(c) for c in norm_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(_escape_md_cell(c) for c in row) + " |" for row in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def render_markdown(
    document: DocumentIR,
    reflow: bool = True,
    include_page_markers: bool = True,
) -> str:
    """Render DocumentIR into clean GitHub-Flavored Markdown."""
    parts: list[str] = []
    if document.title:
        parts.append(f"# {document.title}")

    for pg in document.pages:
        if include_page_markers:
            parts.append(f"<!-- page: {pg.page_number} -->")
        for reg in sorted(pg.regions, key=lambda r: r.reading_order):
            paragraphs = reflow_region_paragraphs(
                reg, language=document.language, enable_reflow=reflow
            )
            if reg.kind == RegionKind.TITLE:
                text = " ".join(paragraphs).strip()
                if text:
                    parts.append(f"# {text}")
            elif reg.kind == RegionKind.SECTION_HEADING:
                text = " ".join(paragraphs).strip()
                if text:
                    parts.append(f"## {text}")
            elif reg.kind == RegionKind.SIDEBAR:
                if paragraphs:
                    quoted = "\n>\n".join(f"> {p}" for p in paragraphs)
                    parts.append(quoted)
            elif reg.kind == RegionKind.TABLE:
                grid = reconstruct_table_cells(reg)
                tbl_md = _format_gfm_table(grid)
                if tbl_md:
                    parts.append(tbl_md)
            elif reg.kind == RegionKind.FIGURE:
                if reg.asset_path:
                    caption = " ".join(paragraphs).strip() or f"Figure (Page {pg.page_number})"
                    parts.append(f"![{caption}]({reg.asset_path})")
            else:
                for p in paragraphs:
                    parts.append(p)

    return "\n\n".join(part for part in parts if part.strip()) + "\n"


class MarkdownDocumentExporter:
    """Exports DocumentIR to GitHub-Flavored Markdown with tables and callouts."""

    def __init__(self, reflow: bool = True, include_page_markers: bool = True) -> None:
        self._reflow = reflow
        self._include_page_markers = include_page_markers

    def export_sync(self, document: DocumentIR, output_path: Path) -> Path:
        """Synchronously render and atomically write Markdown output."""
        md_text = render_markdown(
            document,
            reflow=self._reflow,
            include_page_markers=self._include_page_markers,
        )
        _atomic_write_text(output_path, md_text)
        return output_path

    async def export(self, document: DocumentIR, output_path: Path) -> Path:
        """Asynchronously export DocumentIR as Markdown."""
        return await asyncio.to_thread(self.export_sync, document, output_path)
