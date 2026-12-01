"""XSS-hardened semantic HTML5 exporter over DocumentIR."""

from __future__ import annotations

import asyncio
import html
from pathlib import Path

from flip2pdf.domain.ir import DocumentIR, RegionKind
from flip2pdf.repositories.exporters.json_exporter import _atomic_write_text
from flip2pdf.services.table_reconstructor import reconstruct_table_cells
from flip2pdf.services.text_flow import reflow_region_paragraphs

_EMBEDDED_CSS = (
    "body{font-family:system-ui,-apple-system,sans-serif;max-width:56rem;margin:2rem auto;"
    "padding:0 1rem;line-height:1.55;color:#1f2937}"
    "aside{border-left:4px solid #7c3aed;background:#f5f3ff;padding:.75rem 1rem;margin:1rem 0}"
    "table{border-collapse:collapse;width:100%;margin:1rem 0}"
    "th,td{border:1px solid #d1d5db;padding:.4rem .6rem;text-align:left}"
    "th{background:#f3f4f6}figure{margin:1rem 0}img{max-width:100%;height:auto}"
)


def render_html(document: DocumentIR, reflow: bool = True) -> str:
    """Render DocumentIR into semantic HTML5 with strict html.escape on all dynamic text."""
    esc_title = html.escape(document.title or document.source_id, quote=True)
    esc_lang = html.escape(document.language or "en", quote=True)

    chunks: list[str] = [
        "<!DOCTYPE html>",
        f'<html lang="{esc_lang}">',
        "<head>",
        '<meta charset="utf-8"/>',
        f"<title>{esc_title}</title>",
        f"<style>{_EMBEDDED_CSS}</style>",
        "</head>",
        "<body>",
        "<article>",
        f"<h1>{esc_title}</h1>" if document.title else "",
    ]

    for pg in document.pages:
        chunks.append(f'<section data-page="{pg.page_number}">')
        for reg in sorted(pg.regions, key=lambda r: r.reading_order):
            paragraphs = reflow_region_paragraphs(
                reg, language=document.language, enable_reflow=reflow
            )
            if reg.kind == RegionKind.TITLE:
                txt = html.escape(" ".join(paragraphs).strip(), quote=True)
                if txt:
                    chunks.append(f"<h1>{txt}</h1>")
            elif reg.kind == RegionKind.SECTION_HEADING:
                txt = html.escape(" ".join(paragraphs).strip(), quote=True)
                if txt:
                    chunks.append(f"<h2>{txt}</h2>")
            elif reg.kind == RegionKind.SIDEBAR:
                if paragraphs:
                    inner = "".join(f"<p>{html.escape(p, quote=True)}</p>" for p in paragraphs)
                    chunks.append(f"<aside>{inner}</aside>")
            elif reg.kind == RegionKind.TABLE:
                grid = reconstruct_table_cells(reg)
                if grid:
                    cols = max(len(r) for r in grid)
                    head_cells = "".join(
                        f"<th>{html.escape(c, quote=True)}</th>"
                        for c in (list(grid[0]) + [""] * (cols - len(grid[0])))
                    )
                    body_rows = []
                    for row in grid[1:]:
                        padded = list(row) + [""] * (cols - len(row))
                        cells_html = "".join(
                            f"<td>{html.escape(c, quote=True)}</td>" for c in padded
                        )
                        body_rows.append(f"<tr>{cells_html}</tr>")
                    chunks.append(
                        f"<table><thead><tr>{head_cells}</tr></thead>"
                        f"<tbody>{''.join(body_rows)}</tbody></table>"
                    )
            elif reg.kind == RegionKind.FIGURE:
                if reg.asset_path:
                    src = html.escape(reg.asset_path, quote=True)
                    cap = html.escape(
                        " ".join(paragraphs).strip() or f"Figure (Page {pg.page_number})",
                        quote=True,
                    )
                    chunks.append(
                        f'<figure><img src="{src}" alt="{cap}"/>'
                        f"<figcaption>{cap}</figcaption></figure>"
                    )
            else:
                for p in paragraphs:
                    chunks.append(f"<p>{html.escape(p, quote=True)}</p>")
        chunks.append("</section>")

    chunks.extend(["</article>", "</body>", "</html>", ""])
    return "\n".join(c for c in chunks if c)


class HtmlDocumentExporter:
    """Exports DocumentIR to semantic XSS-escaped HTML5."""

    def __init__(self, reflow: bool = True) -> None:
        self._reflow = reflow

    def export_sync(self, document: DocumentIR, output_path: Path) -> Path:
        """Synchronously render and atomically write HTML5 output."""
        _atomic_write_text(output_path, render_html(document, reflow=self._reflow))
        return output_path

    async def export(self, document: DocumentIR, output_path: Path) -> Path:
        """Asynchronously export DocumentIR as HTML5."""
        return await asyncio.to_thread(self.export_sync, document, output_path)
