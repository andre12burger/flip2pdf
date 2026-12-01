"""MCP server exposing flip2pdf tools to AI agents (compatible with mcp 2.x and 1.x)."""

from __future__ import annotations

import importlib
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from flip2pdf.adapters import resolve_source
from flip2pdf.config.settings import Flip2PdfSettings, configure_logging
from flip2pdf.models import BuildConfig
from flip2pdf.pdf.qa import benchmark_against_ground_truth, generate_visual_qa_pdf
from flip2pdf.pdf.verifier import verify_pdf
from flip2pdf.pipeline.runner import run_build

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer


def _create_mcp_server(name: str) -> MCPServer:
    try:
        mod = importlib.import_module("mcp.server.mcpserver")
        server: MCPServer = mod.MCPServer(name)
        return server
    except ImportError:  # pragma: no cover - fallback for mcp 1.x
        mod = importlib.import_module("mcp.server.fastmcp")
        fallback: MCPServer = mod.FastMCP(name)
        return fallback


configure_logging(Flip2PdfSettings().log_level)

mcp: MCPServer = _create_mcp_server("flip2pdf")


@mcp.tool()
def inspect_source(source: str) -> dict[str, Any]:
    """Inspect a URL, saved HTML, .har file, .pdf, or image folder."""
    spec = resolve_source(source)
    first = spec.pages[0].url or str(spec.pages[0].local_path or "<bytes>")
    return {
        "adapter": spec.adapter_name,
        "title": spec.title,
        "page_count": len(spec.pages),
        "reference_text_pages": len(spec.page_texts),
        "sample_first_page": first,
        "warnings": spec.warnings,
    }


@mcp.tool()
def build_searchable_pdf(
    source: str,
    output_path: str,
    quality: int = 92,
    ocr_engine: str = "auto",
    ocr_lang: str = "auto",
    use_reference_text: bool = True,
) -> dict[str, Any]:
    """Build a high-resolution searchable PDF from a URL, saved HTML, .har, or image folder."""
    cfg = BuildConfig(
        quality=quality,
        ocr_engine=ocr_engine,
        ocr_lang=ocr_lang,
        use_reference_text=use_reference_text,
    )
    report = run_build(source, Path(output_path), cfg)
    return asdict(report)


@mcp.tool()
def ocr_existing_pdf(pdf_path: str, output_path: str, quality: int = 92) -> dict[str, Any]:
    """Apply native OCR with column-aware selectable text to an existing scanned/image PDF."""
    cfg = BuildConfig(quality=quality, ocr_engine="auto")
    report = run_build(pdf_path, Path(output_path), cfg)
    return asdict(report)


@mcp.tool()
def verify_pdf_quality(pdf_path: str) -> dict[str, Any]:
    """Verify PDF integrity, image resolution, page count, and selectable text coverage."""
    return asdict(verify_pdf(pdf_path))


@mcp.tool()
def generate_visual_qa(
    pdf_path: str,
    overlay_output: str,
    pages: str | None = None,
    only_anomalies: bool = False,
) -> dict[str, Any]:
    """Generate a Visual QA overlay PDF with highlights, reading-order badges, and alerts."""
    return asdict(
        generate_visual_qa_pdf(
            pdf_path,
            overlay_output,
            page_spec=pages,
            only_anomalies=only_anomalies,
        )
    )


@mcp.tool()
def benchmark_ocr_against_pdf(
    ground_truth_pdf: str,
    pages: str = "1-10",
    dpi: int = 180,
    ocr_engine: str = "auto",
    ocr_lang: str = "auto",
    overlay_output: str | None = None,
) -> dict[str, Any]:
    """Benchmark flip2pdf OCR and reading-order accuracy against a vector PDF."""
    return asdict(
        benchmark_against_ground_truth(
            ground_truth_pdf,
            page_spec=pages,
            dpi=dpi,
            ocr_engine=ocr_engine,
            ocr_lang=ocr_lang,
            overlay_output=overlay_output,
        )
    )


def main() -> None:
    """Run the flip2pdf MCP server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()
