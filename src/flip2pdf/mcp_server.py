"""FastMCP server exposing flip2pdf tools to AI agents."""

from dataclasses import asdict
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from flip2pdf.adapters import resolve_source
from flip2pdf.models import BuildConfig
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


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
