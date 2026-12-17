"""Unified async CLI v2 for repair, fetch, inspect, and mcp commands."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import pymupdf

from flip2pdf import __version__
from flip2pdf.api.progress import BatchProgressReporter
from flip2pdf.domain.batch import merge_shard_manifests
from flip2pdf.domain.planner import GpuTier
from flip2pdf.main import build_container, fetch_and_build_searchable_pdf
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions
from flip2pdf.services.batch_worker import BatchOptions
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

    p_batch = sub.add_parser(
        "batch-run",
        help="Run a resumable SSD-staged batch repair/OCR/export job (local or Colab GPU).",
    )
    p_batch.add_argument("--input-dir", required=True, help="Root directory containing input PDFs.")
    p_batch.add_argument(
        "--output-dir", required=True, help="Destination root directory for repaired PDFs and IR."
    )
    p_batch.add_argument(
        "--staging-dir",
        default="",
        help="Local SSD staging directory (defaults to system temp / flip2pdf_work).",
    )
    p_batch.add_argument(
        "--manifest",
        default="",
        help="Path to resumable manifest.json (defaults to <output-dir>/manifest.json).",
    )
    p_batch.add_argument(
        "--queue",
        default="",
        help="Optional batch queue JSON file listing relative_path targets.",
    )
    p_batch.add_argument("--lang", default="en", help="Default language hint (en, pt-BR).")
    p_batch.add_argument("--optimize", action="store_true", help="Run lossless PDF optimizer.")
    p_batch.add_argument("--generate-toc", action="store_true", help="Build TOC if absent.")
    p_batch.add_argument(
        "--compress-images",
        action="store_true",
        help="Opt-in recompression for oversized/uncompressed bitmaps.",
    )
    p_batch.add_argument("--no-deep-check", action="store_true", help="Skip DBNet recall pass.")
    p_batch.add_argument("--no-save-ir", action="store_true", help="Skip saving .ir.json output.")
    p_batch.add_argument(
        "--compress-ir",
        action="store_true",
        help="Write gzip-compressed .ir.json.gz artifacts instead of plain .ir.json.",
    )
    p_batch.add_argument(
        "--export-formats",
        default="",
        help="Optional comma-separated export formats: json,markdown,html,xml.",
    )
    p_batch.add_argument(
        "--extract-assets",
        action="store_true",
        help="Extract FIGURE crops when --export-formats is enabled.",
    )
    p_batch.add_argument("--no-reflow", action="store_true", help="Disable paragraph reflow.")
    p_batch.add_argument("--glossary", default="", help="Optional protected-terms glossary path.")
    p_batch.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Maximum pending PDFs to process in this run (0 = unlimited).",
    )
    p_batch.add_argument(
        "--force",
        action="store_true",
        help="Reprocess PDFs even if already marked done with matching SHA-256.",
    )
    p_batch.add_argument(
        "--dry-run",
        action="store_true",
        help="List pending vs skipped items without running OCR or writing outputs.",
    )
    p_batch.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable stderr progress bar output during batch-run.",
    )

    p_plan = sub.add_parser(
        "batch-plan",
        help="Estimate duration/CU, pick GPU fallback order, and emit balanced parallel shards.",
    )
    p_plan.add_argument("--input-dir", required=True, help="Root directory containing input PDFs.")
    p_plan.add_argument("--output-dir", required=True, help="Destination root directory.")
    p_plan.add_argument("--queue", default="", help="Optional batch queue JSON file.")
    p_plan.add_argument("--manifest", default="", help="Optional existing manifest.json.")
    p_plan.add_argument(
        "--policy",
        choices=["balanced", "speed", "economy"],
        default="balanced",
        help="GPU and worker scaling policy.",
    )
    p_plan.add_argument(
        "--max-workers",
        type=int,
        default=2,
        help="Maximum parallel Colab workers/shards.",
    )
    p_plan.add_argument(
        "--target-minutes",
        type=float,
        default=90.0,
        help="Target wall-clock budget in minutes for worker scaling.",
    )
    p_plan.add_argument("--no-deep-check", action="store_true", help="Plan for --no-deep-check.")
    p_plan.add_argument("--no-save-ir", action="store_true", help="Plan for --no-save-ir.")
    p_plan.add_argument("--max-files", type=int, default=0, help="Limit pending items planned.")
    p_plan.add_argument(
        "--eligible-gpus",
        default="",
        help="Optional comma-separated GPU allowlist (e.g. A100,L4,T4).",
    )
    p_plan.add_argument(
        "--shards-dir",
        default="",
        help="When set, write shard_<k>.json queue files atomically into this directory.",
    )
    p_plan.add_argument(
        "--session-prefix",
        default="flip2pdf-s",
        help="Prefix used when naming shard Colab sessions.",
    )

    p_merge = sub.add_parser(
        "batch-merge-manifests",
        help="Merge parallel shard manifest JSON files back into a unified manifest.json.",
    )
    p_merge.add_argument("--input-dir", required=True, help="Batch input root directory.")
    p_merge.add_argument("--output-dir", required=True, help="Batch output root directory.")
    p_merge.add_argument("--base-manifest", required=True, help="Target merged manifest.json.")
    p_merge.add_argument("shards", nargs="+", help="Shard manifest JSON paths to merge.")

    p_colab = sub.add_parser(
        "colab-run",
        help="Zero-touch WSL2/Colab execution over SSH/SCP with adaptive GPU fallback & sharding.",
    )
    p_colab.add_argument("--input-dir", required=True, help="Local root directory of input PDFs.")
    p_colab.add_argument("--output-dir", required=True, help="Local root directory for outputs.")
    p_colab.add_argument("--queue", default="", help="Optional batch queue JSON file.")
    p_colab.add_argument(
        "--policy",
        choices=["balanced", "speed", "economy"],
        default="balanced",
        help="GPU and sharding policy.",
    )
    p_colab.add_argument("--max-workers", type=int, default=2, help="Max parallel Colab GPUs.")
    p_colab.add_argument(
        "--target-minutes",
        type=float,
        default=90.0,
        help="Target wall-clock budget in minutes.",
    )
    p_colab.add_argument("--transport", choices=["ssh", "drive"], default="ssh")
    p_colab.add_argument(
        "--ref",
        default=f"v{__version__}",
        help="flip2pdf git tag/branch for Colab VM.",
    )
    p_colab.add_argument("--lang", default="en", help="Default language hint (en, pt-BR).")
    p_colab.add_argument("--optimize", action="store_true", help="Run lossless PDF optimizer.")
    p_colab.add_argument("--generate-toc", action="store_true", help="Build TOC if absent.")
    p_colab.add_argument(
        "--compress-images", action="store_true", help="Opt-in bitmap compression."
    )
    p_colab.add_argument("--no-deep-check", action="store_true", help="Skip DBNet recall pass.")
    p_colab.add_argument("--no-save-ir", action="store_true", help="Skip saving DocumentIR.")
    p_colab.add_argument("--compress-ir", action="store_true", help="Compress IR to .ir.json.gz.")
    p_colab.add_argument("--max-files", type=int, default=0, help="Limit pending files.")
    p_colab.add_argument(
        "--eligible-gpus",
        default="",
        help="Optional comma-separated GPU allowlist (e.g. A100,L4,T4).",
    )
    p_colab.add_argument(
        "--dry-run", action="store_true", help="Emit plan & status without running."
    )

    p_review = sub.add_parser(
        "review",
        help="Launch the local on-demand PDF & DocumentIR HITL visual review UI.",
    )
    p_review.add_argument("path", help="PDF file or root folder to inspect.")
    p_review.add_argument(
        "--compare-dir",
        default=None,
        help="Optional root folder containing original unprocessed PDFs for Before/After toggle.",
    )
    p_review.add_argument(
        "--state-path",
        default=None,
        help="Optional path to persist HITL review decisions (default: <root>/review_state.json).",
    )
    p_review.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_review.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_review.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the web browser automatically.",
    )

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

    if args.command == "batch-run":
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        staging_dir = (
            Path(args.staging_dir)
            if args.staging_dir
            else Path(tempfile.gettempdir()) / "flip2pdf_work"
        )
        manifest_path = Path(args.manifest) if args.manifest else output_dir / "manifest.json"
        queue_path = Path(args.queue) if args.queue else None
        glossary_path = Path(args.glossary) if args.glossary else container.settings.glossary_path
        glossary = load_glossary(glossary_path)
        exp_formats = tuple(f.strip() for f in args.export_formats.split(",") if f.strip())
        batch_opts = BatchOptions(
            input_dir=input_dir,
            output_dir=output_dir,
            staging_dir=staging_dir,
            manifest_path=manifest_path,
            queue_path=queue_path,
            language=args.lang,
            optimize=bool(args.optimize),
            generate_toc=bool(args.generate_toc),
            compress_images=bool(args.compress_images),
            deep_check=not args.no_deep_check,
            save_ir=not args.no_save_ir,
            compress_ir=bool(args.compress_ir),
            export_formats=exp_formats,
            extract_assets=bool(args.extract_assets),
            reflow=not args.no_reflow,
            max_files=int(args.max_files),
            force=bool(args.force),
            dry_run=bool(args.dry_run),
            glossary=glossary,
        )
        with BatchProgressReporter(enabled=not args.no_progress and not args.dry_run) as reporter:
            summary = await container.batch_worker.run(batch_opts, progress_callback=reporter)
        print(json.dumps(summary.model_dump(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "batch-plan":
        eligible = _parse_eligible_gpus(args.eligible_gpus)
        plan = await asyncio.to_thread(
            container.batch_planner.plan,
            Path(args.input_dir),
            Path(args.output_dir),
            queue_path=Path(args.queue) if args.queue else None,
            manifest_path=Path(args.manifest) if args.manifest else None,
            policy=args.policy,
            max_workers=int(args.max_workers),
            target_minutes=float(args.target_minutes),
            deep_check=not args.no_deep_check,
            save_ir=not args.no_save_ir,
            max_files=int(args.max_files),
            eligible_gpus=eligible,
            session_prefix=args.session_prefix,
        )
        if args.shards_dir:
            plan = await asyncio.to_thread(
                container.batch_planner.write_shard_queues, plan, Path(args.shards_dir)
            )
        print(json.dumps(plan.model_dump(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "batch-merge-manifests":
        merged = await asyncio.to_thread(
            merge_shard_manifests,
            Path(args.base_manifest),
            [Path(p) for p in args.shards],
            Path(args.input_dir),
            Path(args.output_dir),
        )
        print(
            json.dumps(
                {
                    "manifest_path": str(Path(args.base_manifest).resolve()),
                    "total_entries": len(merged.entries),
                    "updated_at": merged.updated_at,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "colab-run":
        eligible = _parse_eligible_gpus(args.eligible_gpus)
        in_dir = Path(args.input_dir)
        out_dir = Path(args.output_dir)
        plan = await asyncio.to_thread(
            container.batch_planner.plan,
            in_dir,
            out_dir,
            queue_path=Path(args.queue) if args.queue else None,
            policy=args.policy,
            max_workers=int(args.max_workers),
            target_minutes=float(args.target_minutes),
            deep_check=not args.no_deep_check,
            save_ir=not args.no_save_ir,
            max_files=int(args.max_files),
            eligible_gpus=eligible,
        )
        report = await container.colab_bridge.run_plan(
            plan,
            in_dir,
            out_dir,
            transport=args.transport,
            flip2pdf_ref=args.ref,
            default_language=args.lang,
            optimize=bool(args.optimize),
            generate_toc=bool(args.generate_toc),
            compress_images=bool(args.compress_images),
            compress_ir=bool(args.compress_ir),
            dry_run=bool(args.dry_run),
        )
        status = await container.colab_bridge.get_status()
        print(
            json.dumps(
                {
                    "colab_status": status.model_dump(),
                    "plan": plan.model_dump(),
                    "run": report.model_dump(),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    return 0


def _parse_eligible_gpus(raw: str) -> tuple[GpuTier, ...] | None:
    valid: dict[str, GpuTier] = {"T4": "T4", "L4": "L4", "G4": "G4", "A100": "A100"}
    parts = [valid[tok.strip().upper()] for tok in raw.split(",") if tok.strip().upper() in valid]
    return tuple(parts) if parts else None


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for flip2pdf v2."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "review":
        from flip2pdf.api.review_server import run_review_server

        return run_review_server(
            Path(args.path),
            compare_dir=Path(args.compare_dir) if args.compare_dir else None,
            state_path=Path(args.state_path) if args.state_path else None,
            host=str(args.host),
            port=int(args.port),
            open_browser=not bool(args.no_browser),
        )
    if args.command == "mcp":
        from flip2pdf.api.mcp_server import main as mcp_main

        mcp_main()
        return 0
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
