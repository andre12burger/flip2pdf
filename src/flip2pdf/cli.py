"""Command-line interface for flip2pdf."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from flip2pdf.adapters import resolve_source
from flip2pdf.models import BuildConfig
from flip2pdf.pdf.qa import benchmark_against_ground_truth, generate_visual_qa_pdf
from flip2pdf.pdf.verifier import inspect_pdf_pages, verify_pdf
from flip2pdf.pipeline.runner import run_build


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flip2pdf",
        description="Build fast, high-resolution, searchable PDFs from flipbooks, HARs, saved HTML, image folders, or PDFs.",
    )
    sub = parser.add_subparsers(dest="command")

    p_inspect = sub.add_parser("inspect", help="Inspect a source without building a PDF.")
    p_inspect.add_argument("source", help="URL, .html, .har, .pdf, or image folder.")

    p_verify = sub.add_parser(
        "verify", help="Verify PDF resolution, page count, and selectable text."
    )
    p_verify.add_argument("pdf_path", help="Path to the PDF file to check.")
    p_verify.add_argument(
        "--csv", dest="csv_path", help="Optional output CSV path for per-page audit stats."
    )
    p_verify.add_argument(
        "--visual-out",
        dest="visual_out",
        help="Generate a human-inspectable 'permanent Ctrl+A' Visual QA overlay PDF.",
    )
    p_verify.add_argument(
        "--pages", default=None, help="Optional 1-based page range for visual QA (e.g. '1-10,15')."
    )
    p_verify.add_argument("--code", default="", help="Book code for CSV export (e.g. HOTDQ).")
    p_verify.add_argument("--lang", default="EN", help="Language tag for CSV export (default: EN).")
    p_verify.add_argument("--title", default="", help="Material title for CSV export.")
    p_verify.add_argument(
        "--anomalies-only", action="store_true", help="Export only non-OK pages to CSV/visual QA."
    )

    p_bench = sub.add_parser(
        "benchmark",
        help="Benchmark flip2pdf OCR accuracy against an official vector PDF (e.g. WotC Basic Rules).",
    )
    p_bench.add_argument(
        "ground_truth_pdf",
        help="Path to an official vector PDF with known-perfect selectable text.",
    )
    p_bench.add_argument(
        "--pages", default="1-10", help="1-based page range to test (default: 1-10)."
    )
    p_bench.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Rasterization DPI to simulate scan/flipbook (default: 180).",
    )
    p_bench.add_argument(
        "--ocr", default="auto", choices=["auto", "winrt", "rapidocr", "none"], help="OCR backend."
    )
    p_bench.add_argument("--lang", default="auto", help="OCR language tag (default: auto).")
    p_bench.add_argument(
        "--visual-out", dest="visual_out", help="Optional Visual QA overlay PDF output path."
    )
    p_bench.add_argument(
        "--ocr-out", dest="ocr_out", help="Optional path to keep the rebuilt OCR PDF."
    )

    p_setup = sub.add_parser(
        "setup", help="Install optional Windows OCR language pack (triggers UAC prompt)."
    )
    p_setup.add_argument(
        "--lang", default="en-US", help="BCP-47 language tag to install (default: en-US)."
    )

    p_build = sub.add_parser("build", help="Build a searchable PDF from a source.")
    p_build.add_argument("source", help="URL, .html, .har, .pdf, or image folder.")
    p_build.add_argument("-o", "--output", required=True, help="Output PDF path.")
    p_build.add_argument("--quality", type=int, default=92, help="JPEG quality (default: 92).")
    p_build.add_argument(
        "--ocr",
        default="auto",
        choices=["auto", "winrt", "rapidocr", "none"],
        help="OCR backend (default: auto).",
    )
    p_build.add_argument("--concurrency", type=int, default=6, help="Max concurrent downloads.")
    p_build.add_argument(
        "--lang",
        default="auto",
        help="OCR language tag, e.g. en-US (default: auto = English if installed, else Windows profile language).",
    )
    p_build.add_argument(
        "--no-reference-text",
        action="store_true",
        help="Do not correct OCR words with the original text exposed by the flipbook CDN.",
    )

    # Allow shorthand: flip2pdf <source> -o <output>
    args, unknown = parser.parse_known_args(argv)
    if args.command is None:
        args = p_build.parse_args(argv)
        args.command = "build"
    elif unknown:
        parser.parse_args(argv)

    if args.command == "inspect":
        spec = resolve_source(args.source)
        print(
            json.dumps(
                {
                    "adapter": spec.adapter_name,
                    "title": spec.title,
                    "page_count": len(spec.pages),
                    "reference_text_pages": len(spec.page_texts),
                    "sample_first_page": spec.pages[0].url
                    or str(spec.pages[0].local_path or "<bytes>"),
                    "warnings": spec.warnings,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "verify":
        report = verify_pdf(args.pdf_path)
        out_payload = asdict(report)
        if args.visual_out:
            qa_rep = generate_visual_qa_pdf(
                args.pdf_path,
                args.visual_out,
                page_spec=args.pages,
                only_anomalies=args.anomalies_only,
            )
            out_payload["visual_qa"] = asdict(qa_rep)
        if args.csv_path:
            import csv

            pages = inspect_pdf_pages(args.pdf_path, anomalies_only=args.anomalies_only)
            title = args.title or Path(args.pdf_path).stem
            out_csv = Path(args.csv_path)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "Code",
                        "Language",
                        "Material Title",
                        "Page #",
                        "Width (px)",
                        "Chars",
                        "Words",
                        "OCR Lines",
                        "Page Status",
                        "Notes",
                    ]
                )
                for p in pages:
                    w.writerow(
                        [
                            args.code,
                            args.lang,
                            title,
                            p.page_num,
                            p.width_px,
                            p.chars,
                            p.words,
                            p.lines,
                            p.suggested_status,
                            "",
                        ]
                    )
        print(json.dumps(out_payload, indent=2, ensure_ascii=False))
        return 0 if report.status == "OK" else 2

    if args.command == "benchmark":
        bench = benchmark_against_ground_truth(
            args.ground_truth_pdf,
            page_spec=args.pages,
            dpi=args.dpi,
            ocr_engine=args.ocr,
            ocr_lang=args.lang,
            overlay_output=args.visual_out,
            ocr_pdf_output=args.ocr_out,
        )
        print(json.dumps(asdict(bench), indent=2, ensure_ascii=False))
        return 0

    if args.command == "setup":
        from flip2pdf.ocr.winrt_ocr import install_windows_ocr_language

        res = install_windows_ocr_language(args.lang)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("installed") else 1

    cfg = BuildConfig(
        quality=args.quality,
        ocr_engine=args.ocr,
        ocr_lang=args.lang,
        max_concurrency=args.concurrency,
        use_reference_text=not args.no_reference_text,
    )
    report = run_build(args.source, Path(args.output), cfg)
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
