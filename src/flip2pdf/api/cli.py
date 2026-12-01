"""Unified async CLI v2 for repair, fetch, inspect, and mcp commands."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import pymupdf

from flip2pdf.main import build_container, fetch_and_build_searchable_pdf
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions
from flip2pdf.services.text_postprocessor import load_glossary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flip2pdf",
        description="flip2pdf v2 CLI: surgical PDF repair/optimization, streaming fetch, and MCP.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a PDF's text/image composition.")
    p_inspect.add_argument("pdf_path", help="Path to PDF file.")

    p_repair = sub.add_parser(
        "repair",
        help="Surgically classify, repair OCR, and optionally optimize an existing PDF.",
    )
    p_repair.add_argument("pdf_path", help="Input PDF path.")
    p_repair.add_argument("-o", "--output", required=True, help="Output PDF path.")
    p_repair.add_argument("--lang", default="en", help="Language hint (en, pt-BR).")
    p_repair.add_argument("--optimize", action="store_true", help="Run lossless PDF optimizer.")
    p_repair.add_argument("--generate-toc", action="store_true", help="Build TOC if absent.")
    p_repair.add_argument(
        "--compress-images",
        action="store_true",
        help="Opt-in recompression for oversized/uncompressed bitmaps.",
    )
    p_repair.add_argument("--save-ir", default="", help="Optional DocumentIR .ir.json path.")
    p_repair.add_argument("--glossary", default="", help="Optional protected-terms glossary path.")
    p_repair.add_argument("--no-deep-check", action="store_true", help="Skip DBNet recall pass.")

    p_fetch = sub.add_parser(
        "fetch",
        help="Stream pages from flipbook URL, HAR, HTML, PDF, or folder into a searchable PDF.",
    )
    p_fetch.add_argument("source", help="URL, .html, .har, .pdf, or image directory.")
    p_fetch.add_argument("-o", "--output", required=True, help="Output PDF path.")
    p_fetch.add_argument("--lang", default="en", help="Language hint (en, pt-BR).")
    p_fetch.add_argument(
        "--no-resume", action="store_true", help="Ignore existing disk checkpoints."
    )
    p_fetch.add_argument("--optimize", action="store_true", help="Run lossless PDF optimizer.")
    p_fetch.add_argument("--generate-toc", action="store_true", help="Build TOC if absent.")
    p_fetch.add_argument("--save-ir", default="", help="Optional DocumentIR .ir.json path.")

    p_export = sub.add_parser(
        "export",
        help="Export a .ir.json or PDF to JSON, Markdown, HTML5, and/or XML.",
    )
    p_export.add_argument("input_path", help="Input .ir.json or .pdf file.")
    p_export.add_argument("-o", "--output-dir", required=True, help="Target export directory.")
    p_export.add_argument(
        "--formats",
        default="json,markdown",
        help="Comma-separated formats: json,markdown,html,xml.",
    )
    p_export.add_argument(
        "--extract-assets",
        action="store_true",
        help="Crop FIGURE regions into <output-dir>/assets/ PNGs.",
    )
    p_export.add_argument("--no-reflow", action="store_true", help="Disable paragraph reflow.")
    p_export.add_argument("--pdf-source", default="", help="Optional source PDF for asset crops.")
    p_export.add_argument("--lang", default="en", help="Language hint when input is a raw PDF.")

    sub.add_parser("mcp", help="Run flip2pdf MCP v2 server over stdio.")
    return parser


def _inspect_pdf_summary(pdf_path: Path) -> dict[str, Any]:
    pm: Any = pymupdf
    doc = pm.open(pdf_path)
    try:
        total_words = sum(int(len(doc[i].get_text("words"))) for i in range(int(doc.page_count)))
        has_toc = len(doc.get_toc()) > 0
        page_count = int(doc.page_count)
    finally:
        doc.close()
    return {
        "pdf_path": str(pdf_path.resolve()),
        "page_count": page_count,
        "total_words": total_words,
        "has_toc": has_toc,
        "size_mb": round(pdf_path.stat().st_size / (1024.0 * 1024.0), 2),
    }


async def _run_async(args: argparse.Namespace) -> int:
    container = build_container()

    if args.command == "inspect":
        payload = await asyncio.to_thread(_inspect_pdf_summary, Path(args.pdf_path))
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "repair":
        glossary_path = Path(args.glossary) if args.glossary else container.settings.glossary_path
        glossary = load_glossary(glossary_path)
        save_ir = Path(args.save_ir) if args.save_ir else None
        opts = OptimizeOptions(
            generate_toc=bool(args.generate_toc),
            compress_images=bool(args.compress_images),
            max_image_dpi=container.settings.max_image_dpi,
        )
        rep = await container.repair_service.repair_pdf(
            src_pdf=Path(args.pdf_path),
            dst_pdf=Path(args.output),
            language=args.lang,
            deep_check=not args.no_deep_check,
            optimize=bool(args.optimize),
            optimize_options=opts,
            save_ir_path=save_ir,
            glossary=glossary,
        )
        print(json.dumps(rep.model_dump(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "fetch":
        save_ir = Path(args.save_ir) if args.save_ir else None
        payload = await fetch_and_build_searchable_pdf(
            container=container,
            source=args.source,
            output_pdf=Path(args.output),
            language=args.lang,
            resume=not args.no_resume,
            optimize=bool(args.optimize),
            generate_toc=bool(args.generate_toc),
            save_ir_path=save_ir,
        )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "export":
        fmt_list = [f.strip() for f in args.formats.split(",") if f.strip()]
        pdf_src = Path(args.pdf_source) if args.pdf_source else None
        exp_rep = await container.export_service.export_from_path(
            input_path=Path(args.input_path),
            output_dir=Path(args.output_dir),
            formats=fmt_list,
            extract_assets=bool(args.extract_assets),
            pdf_source=pdf_src,
            reflow=not args.no_reflow,
            language=args.lang,
        )
        print(json.dumps(exp_rep.model_dump(), indent=2, ensure_ascii=False))
        return 0

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for flip2pdf v2."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "mcp":
        from flip2pdf.api.mcp_server import main as mcp_main

        mcp_main()
        return 0
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
