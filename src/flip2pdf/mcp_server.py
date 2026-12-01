"""FastMCP server exposing flip2pdf tools to AI agents."""

from dataclasses import asdict
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from flip2pdf.adapters import resolve_source
from flip2pdf.models import BuildConfig
from flip2pdf.pdf.qa import benchmark_against_ground_truth, generate_visual_qa_pdf
from flip2pdf.pdf.verifier import verify_pdf
from flip2pdf.pipeline.runner import run_build

mcp = FastMCP("flip2pdf")


@mcp.tool()
def inspect_source(source: str) -> dict:
    """Inspect a URL, saved HTML, .har file, .pdf, or image folder and return adapter and page count."""
    spec = resolve_source(source)
    return {
        "adapter": spec.adapter_name,
        "title": spec.title,
        "page_count": len(spec.pages),
        "reference_text_pages": len(spec.page_texts),
        "sample_first_page": spec.pages[0].url or str(spec.pages[0].local_path or "<bytes>"),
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
) -> dict:
    """Build a high-resolution searchable PDF from a URL, saved HTML, .har file, or image folder.

    ocr_lang: BCP-47 tag such as 'en-US' ('auto' prefers English when installed).
    use_reference_text: fix OCR spelling with the original text exposed by flipbook CDNs (AnyFlip/FlipHTML5).
    """
    cfg = BuildConfig(
        quality=quality,
        ocr_engine=ocr_engine,
        ocr_lang=ocr_lang,
        use_reference_text=use_reference_text,
    )
    report = run_build(source, Path(output_path), cfg)
    return asdict(report)


@mcp.tool()
def ocr_existing_pdf(pdf_path: str, output_path: str, quality: int = 92) -> dict:
    """Apply fast native OCR with column-aware selectable text to an existing scanned/image PDF."""
    cfg = BuildConfig(quality=quality, ocr_engine="auto")
    report = run_build(pdf_path, Path(output_path), cfg)
    return asdict(report)


@mcp.tool()
def verify_pdf_quality(pdf_path: str) -> dict:
    """Verify PDF integrity, image resolution, page count, and selectable text coverage."""
    return asdict(verify_pdf(pdf_path))


@mcp.tool()
def generate_visual_qa(
    pdf_path: str,
    overlay_output: str,
    pages: str | None = None,
    only_anomalies: bool = False,
) -> dict:
    """Generate a 'permanent Ctrl+A' Visual QA overlay PDF with green selectable-text boxes, blue reading-order badges, red missed-text alerts, and 0-100 quality scores."""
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
) -> dict:
    """Benchmark flip2pdf OCR + column reading-order accuracy against an official vector PDF (e.g. WotC Basic Rules)."""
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
    mcp.run()


if __name__ == "__main__":
    main()
