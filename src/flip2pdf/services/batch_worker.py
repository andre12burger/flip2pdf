"""Resumable SSD-staged batch worker service for large PDF collections (Colab / local)."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import shutil
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import structlog
from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.domain.batch import (
    BatchItemStatus,
    BatchManifest,
    BatchManifestEntry,
    BatchProgressEvent,
    BatchQueueItem,
    BatchRunSummary,
    atomic_write_bytes,
    load_batch_queue,
    load_manifest,
    save_manifest_atomic,
    validate_relative_batch_path,
)
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions
from flip2pdf.services.export_service import ExportService
from flip2pdf.services.pdf_repair_service import RepairReport

logger = structlog.get_logger(__name__)


class PdfRepairProtocol(Protocol):
    """Structural interface implemented by PdfRepairService for loose batch coupling."""

    async def repair_pdf(
        self,
        src_pdf: Path,
        dst_pdf: Path,
        language: str = "en",
        page_indices: Sequence[int] | None = None,
        deep_check: bool = True,
        optimize: bool = False,
        optimize_options: OptimizeOptions | None = None,
        save_ir_path: Path | None = None,
        glossary: frozenset[str] = ...,
    ) -> RepairReport: ...


class BatchOptions(BaseModel):
    """Immutable configuration controlling a single flip2pdf batch-run execution."""

    model_config = ConfigDict(frozen=True)

    input_dir: Path
    output_dir: Path
    staging_dir: Path
    manifest_path: Path
    queue_path: Path | None = None
    language: str = "en"
    optimize: bool = False
    generate_toc: bool = False
    compress_images: bool = False
    deep_check: bool = True
    save_ir: bool = True
    compress_ir: bool = False
    export_formats: tuple[str, ...] = ()
    extract_assets: bool = False
    reflow: bool = True
    max_files: int = Field(default=0, ge=0)
    force: bool = False
    dry_run: bool = False
    isolated_subprocess: bool = False
    process_timeout_s: float = Field(default=900.0, gt=0.0)
    glossary: frozenset[str] = frozenset()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_copy_file(src: Path, dst: Path, prefix: str = ".out_") -> None:
    atomic_write_bytes(dst, src.read_bytes(), prefix=prefix)


def _atomic_copy_tree(src_dir: Path, dst_dir: Path, output_root: Path) -> dict[str, str]:
    copied: dict[str, str] = {}
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(src_dir).as_posix()
        _, target = validate_relative_batch_path(
            output_root, f"{dst_dir.relative_to(output_root.resolve()).as_posix()}/{rel}"
        )
        _atomic_copy_file(item, target, prefix=".exp_")
        copied[rel] = str(target)
    return copied


class BatchWorkerService:
    """Processes PDFs one at a time via local SSD staging and atomic resumable manifests."""

    def __init__(
        self,
        repair_service: PdfRepairProtocol,
        export_service: ExportService | None = None,
    ) -> None:
        self._repair_service = repair_service
        self._export_service = export_service

    @staticmethod
    def _discover_items(
        options: BatchOptions,
    ) -> tuple[tuple[BatchQueueItem, str, Path, Path], ...]:
        if options.queue_path is not None:
            raw_items = load_batch_queue(options.queue_path)
        else:
            input_root = options.input_dir.resolve()
            if not input_root.is_dir():
                return ()
            pdfs = sorted(
                (p for p in input_root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
                key=lambda p: p.relative_to(input_root).as_posix().lower(),
            )
            raw_items = tuple(
                BatchQueueItem(relative_path=p.relative_to(input_root).as_posix()) for p in pdfs
            )

        resolved: list[tuple[BatchQueueItem, str, Path, Path]] = []
        seen: set[str] = set()
        for item in raw_items:
            norm_rel, src_path = validate_relative_batch_path(options.input_dir, item.relative_path)
            _, dst_pdf = validate_relative_batch_path(options.output_dir, norm_rel)
            if norm_rel in seen:
                continue
            seen.add(norm_rel)
            resolved.append((item, norm_rel, src_path, dst_pdf))
        return tuple(resolved)

    async def run(
        self,
        options: BatchOptions,
        progress_callback: Callable[[BatchProgressEvent], None] | None = None,
    ) -> BatchRunSummary:
        """Execute or dry-run a resumable batch job over an input directory or explicit queue."""
        t_start = time.perf_counter()
        manifest: BatchManifest = await asyncio.to_thread(
            load_manifest,
            options.manifest_path,
            options.input_dir,
            options.output_dir,
        )
        discovered = await asyncio.to_thread(self._discover_items, options)

        entries: dict[str, BatchManifestEntry] = dict(manifest.entries)
        pending: list[tuple[BatchQueueItem, str, Path, Path, str]] = []
        run_items: list[BatchManifestEntry] = []
        skipped_count = 0

        for item, norm_rel, src_pdf, dst_pdf in discovered:
            if options.max_files > 0 and len(pending) >= options.max_files:
                break

            existing = entries.get(norm_rel)
            in_sha = ""
            if (
                not options.force
                and existing is not None
                and existing.status == BatchItemStatus.DONE
                and existing.input_sha256
                and dst_pdf.is_file()
                and src_pdf.is_file()
            ):
                in_sha = await asyncio.to_thread(_sha256_file, src_pdf)
                if existing.input_sha256 == in_sha:
                    skipped_count += 1
                    run_items.append(
                        existing.model_copy(
                            update={"status": BatchItemStatus.SKIPPED, "updated_at": _utc_now_iso()}
                        )
                    )
                    continue
            pending.append((item, norm_rel, src_pdf, dst_pdf, in_sha))

        if options.dry_run:
            for item, norm_rel, _src_pdf, dst_pdf, in_sha in pending:
                run_items.append(
                    BatchManifestEntry(
                        relative_path=norm_rel,
                        file_id=item.file_id,
                        status=BatchItemStatus.PENDING,
                        input_sha256=in_sha,
                        output_pdf=str(dst_pdf),
                        updated_at=_utc_now_iso(),
                    )
                )
            return BatchRunSummary(
                manifest_path=str(options.manifest_path.resolve()),
                total_discovered=len(discovered),
                processed=0,
                skipped=skipped_count,
                failed=0,
                dry_run=True,
                elapsed_seconds=round(time.perf_counter() - t_start, 3),
                items=tuple(run_items),
            )

        options.staging_dir.mkdir(parents=True, exist_ok=True)
        options.output_dir.mkdir(parents=True, exist_ok=True)

        processed_count = 0
        failed_count = 0
        total_pending = len(pending)

        if progress_callback is not None:
            progress_callback(
                BatchProgressEvent(
                    stage="start",
                    total=total_pending,
                    skipped_count=skipped_count,
                )
            )

        for idx, (item, norm_rel, src_pdf, dst_pdf, in_sha) in enumerate(pending, start=1):
            item_t0 = time.perf_counter()
            if progress_callback is not None:
                progress_callback(
                    BatchProgressEvent(
                        stage="item_start",
                        index=idx,
                        total=total_pending,
                        relative_path=norm_rel,
                        done_count=processed_count,
                        failed_count=failed_count,
                        skipped_count=skipped_count,
                    )
                )
            item_lang = item.language or options.language
            item_stage = options.staging_dir / f"item_{uuid4().hex[:12]}"
            entry: BatchManifestEntry

            try:
                if not src_pdf.is_file():
                    raise FileNotFoundError(f"Source PDF not found: {src_pdf}")

                item_stage.mkdir(parents=True, exist_ok=True)
                doc_name = Path(norm_rel).name
                doc_stem_rel = norm_rel[:-4] if norm_rel.lower().endswith(".pdf") else norm_rel
                staged_in = item_stage / doc_name
                staged_out = item_stage / f".repaired_{doc_name}"
                needs_ir = options.save_ir or bool(options.export_formats)
                staged_ir = (item_stage / f"{Path(norm_rel).stem}.ir.json") if needs_ir else None

                await asyncio.to_thread(_atomic_copy_file, src_pdf, staged_in, ".stage_in_")
                if not in_sha:
                    in_sha = await asyncio.to_thread(_sha256_file, staged_in)

                opt_opts = OptimizeOptions(
                    generate_toc=options.generate_toc,
                    compress_images=options.compress_images,
                )
                repair_rep = await self._repair_service.repair_pdf(
                    src_pdf=staged_in,
                    dst_pdf=staged_out,
                    language=item_lang,
                    deep_check=options.deep_check,
                    optimize=options.optimize,
                    optimize_options=opt_opts,
                    save_ir_path=staged_ir,
                    glossary=options.glossary,
                )

                await asyncio.to_thread(_atomic_copy_file, staged_out, dst_pdf, ".pdf_out_")

                final_ir_path: str | None = None
                if options.save_ir and staged_ir is not None and staged_ir.is_file():
                    ir_rel = (
                        f"{doc_stem_rel}.ir.json.gz"
                        if options.compress_ir
                        else f"{doc_stem_rel}.ir.json"
                    )
                    _, ir_dst = validate_relative_batch_path(options.output_dir, ir_rel)
                    ir_bytes = await asyncio.to_thread(staged_ir.read_bytes)
                    if options.compress_ir:
                        ir_bytes = await asyncio.to_thread(gzip.compress, ir_bytes, 6)
                    await asyncio.to_thread(atomic_write_bytes, ir_dst, ir_bytes, ".ir_out_")
                    final_ir_path = str(ir_dst)

                exported_map: dict[str, str] = {}
                if (
                    options.export_formats
                    and self._export_service is not None
                    and staged_ir is not None
                    and staged_ir.is_file()
                ):
                    staged_export_dir = item_stage / "exports"
                    await self._export_service.export_from_path(
                        input_path=staged_ir,
                        output_dir=staged_export_dir,
                        formats=options.export_formats,
                        extract_assets=options.extract_assets,
                        pdf_source=staged_out,
                        reflow=options.reflow,
                        language=item_lang,
                    )
                    export_rel = f"{doc_stem_rel}_exports"
                    _, dst_export_dir = validate_relative_batch_path(options.output_dir, export_rel)
                    exported_map = await asyncio.to_thread(
                        _atomic_copy_tree,
                        staged_export_dir,
                        dst_export_dir,
                        options.output_dir,
                    )

                processed_count += 1
                entry = BatchManifestEntry(
                    relative_path=norm_rel,
                    file_id=item.file_id,
                    status=BatchItemStatus.DONE,
                    input_sha256=in_sha,
                    output_pdf=str(dst_pdf),
                    ir_path=final_ir_path,
                    exported_outputs=exported_map,
                    total_pages=repair_rep.total_pages,
                    class_counts=repair_rep.class_counts,
                    pages_repaired=repair_rep.pages_repaired,
                    elapsed_seconds=round(time.perf_counter() - item_t0, 3),
                    updated_at=_utc_now_iso(),
                )
            except Exception as exc:
                failed_count += 1
                logger.error(
                    "batch_item_failed",
                    relative_path=norm_rel,
                    error=str(exc),
                )
                entry = BatchManifestEntry(
                    relative_path=norm_rel,
                    file_id=item.file_id,
                    status=BatchItemStatus.FAILED,
                    input_sha256=in_sha,
                    elapsed_seconds=round(time.perf_counter() - item_t0, 3),
                    error_message=str(exc),
                    updated_at=_utc_now_iso(),
                )
            finally:
                await asyncio.to_thread(shutil.rmtree, item_stage, True)

            entries[norm_rel] = entry
            run_items.append(entry)
            manifest = BatchManifest(
                input_dir=str(options.input_dir.resolve()),
                output_dir=str(options.output_dir.resolve()),
                updated_at=_utc_now_iso(),
                entries=dict(entries),
            )
            await asyncio.to_thread(save_manifest_atomic, manifest, options.manifest_path)

            if progress_callback is not None:
                avg_per_page = (
                    round(entry.elapsed_seconds / entry.total_pages, 3)
                    if entry.total_pages > 0
                    else 0.0
                )
                progress_callback(
                    BatchProgressEvent(
                        stage="item_done",
                        index=idx,
                        total=total_pending,
                        relative_path=norm_rel,
                        status=entry.status,
                        pages=entry.total_pages,
                        elapsed_seconds=entry.elapsed_seconds,
                        avg_sec_per_page=avg_per_page,
                        done_count=processed_count,
                        failed_count=failed_count,
                        skipped_count=skipped_count,
                    )
                )

        total_elapsed = round(time.perf_counter() - t_start, 3)
        if progress_callback is not None:
            progress_callback(
                BatchProgressEvent(
                    stage="complete",
                    index=total_pending,
                    total=total_pending,
                    elapsed_seconds=total_elapsed,
                    done_count=processed_count,
                    failed_count=failed_count,
                    skipped_count=skipped_count,
                )
            )

        return BatchRunSummary(
            manifest_path=str(options.manifest_path.resolve()),
            total_discovered=len(discovered),
            processed=processed_count,
            skipped=skipped_count,
            failed=failed_count,
            dry_run=False,
            elapsed_seconds=total_elapsed,
            items=tuple(run_items),
        )
