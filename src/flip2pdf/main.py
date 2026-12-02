"""Composition root wiring settings, logging, OCR/layout singletons, and services."""

from __future__ import annotations

import asyncio
import hashlib
import io
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from flip2pdf.config.settings import Flip2PdfSettings, configure_logging
from flip2pdf.domain.exceptions import SourceAdapterError
from flip2pdf.domain.ir import save_document_ir
from flip2pdf.repositories.adapters.anyflip_adapter import AnyFlipStreamAdapter
from flip2pdf.repositories.adapters.fliphtml5_adapter import FlipHtml5StreamAdapter
from flip2pdf.repositories.adapters.har_adapter import HarStreamAdapter
from flip2pdf.repositories.adapters.http_fetcher import ResilientHttpFetcher
from flip2pdf.repositories.adapters.local_dir_adapter import LocalDirStreamAdapter
from flip2pdf.repositories.adapters.pdf_stream_adapter import PdfStreamAdapter
from flip2pdf.repositories.adapters.saved_html_adapter import SavedHtmlStreamAdapter
from flip2pdf.repositories.checkpoint_store import DiskCheckpointStore
from flip2pdf.repositories.interfaces import (
    LayoutAnalyzer,
    PageSourceAdapter,
    StreamPageAsset,
    TextDetector,
    TextRecognizer,
)
from flip2pdf.repositories.ocr.dbnet_detector import DbNetTextDetector
from flip2pdf.repositories.ocr.layout_analyzer import (
    HeuristicLayoutAnalyzer,
    RapidLayoutAnalyzer,
)
from flip2pdf.repositories.ocr.onnx_recognizer import OnnxLatinTextRecognizer
from flip2pdf.repositories.ocr.winrt_recognizer import WinRtTextRecognizer
from flip2pdf.repositories.pdf.asset_extractor import AssetExtractor
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions, PdfOptimizer
from flip2pdf.repositories.pdf.surgical_emitter import SurgicalPdfEmitter
from flip2pdf.services.batch_planner import BatchPlannerService
from flip2pdf.services.batch_worker import BatchWorkerService
from flip2pdf.services.cascade_ocr import CascadeOcrService
from flip2pdf.services.colab_bridge import ColabBridgeService
from flip2pdf.services.export_service import ExportService
from flip2pdf.services.pdf_repair_service import PdfRepairService
from flip2pdf.services.pipeline_orchestrator import PipelineResult, StreamingPipelineOrchestrator
from flip2pdf.services.text_postprocessor import load_glossary


@dataclass(slots=True)
class AppContainer:
    """Dependency injection container holding shared singleton sessions per process."""

    settings: Flip2PdfSettings
    detector: TextDetector
    layout_analyzer: LayoutAnalyzer
    primary_recognizer: TextRecognizer
    rescue_recognizer: TextRecognizer
    cascade_ocr: CascadeOcrService
    emitter: SurgicalPdfEmitter
    optimizer: PdfOptimizer
    repair_service: PdfRepairService
    export_service: ExportService
    batch_worker: BatchWorkerService
    batch_planner: BatchPlannerService
    colab_bridge: ColabBridgeService
    http_fetcher: ResilientHttpFetcher


def build_container(settings: Flip2PdfSettings | None = None) -> AppContainer:
    """Build AppContainer wiring all repositories and services according to settings."""
    cfg = settings or Flip2PdfSettings()
    configure_logging(cfg.log_level)

    detector = DbNetTextDetector(use_directml=cfg.use_directml, device=cfg.device)
    layout_analyzer: LayoutAnalyzer = (
        HeuristicLayoutAnalyzer()
        if cfg.layout_backend == "heuristic"
        else RapidLayoutAnalyzer(
            use_directml=cfg.use_directml,
            fallback_on_error=True,
            device=cfg.device,
        )
    )
    onnx_rec = OnnxLatinTextRecognizer(use_directml=cfg.use_directml, device=cfg.device)

    if cfg.ocr_provider == "winrt" and sys.platform == "win32":
        primary_rec: TextRecognizer = WinRtTextRecognizer()
    else:
        primary_rec = onnx_rec

    cascade_ocr = CascadeOcrService(
        detector=detector,
        layout_analyzer=layout_analyzer,
        primary_recognizer=primary_rec,
        rescue_recognizer=onnx_rec,
        ios_threshold=cfg.rescue_ios_threshold,
        conf_threshold=cfg.rescue_confidence_threshold,
        min_crop_height_px=cfg.min_crop_height_px,
    )
    emitter = SurgicalPdfEmitter()
    optimizer = PdfOptimizer()
    repair_service = PdfRepairService(
        cascade_ocr=cascade_ocr,
        detector=detector,
        emitter=emitter,
        optimizer=optimizer,
        settings=cfg,
    )
    export_service = ExportService(
        asset_extractor=AssetExtractor(),
        repair_service=repair_service,
    )
    batch_worker = BatchWorkerService(
        repair_service=repair_service,
        export_service=export_service,
    )
    batch_planner = BatchPlannerService()
    colab_bridge = ColabBridgeService()
    http_fetcher = ResilientHttpFetcher()

    return AppContainer(
        settings=cfg,
        detector=detector,
        layout_analyzer=layout_analyzer,
        primary_recognizer=primary_rec,
        rescue_recognizer=onnx_rec,
        cascade_ocr=cascade_ocr,
        emitter=emitter,
        optimizer=optimizer,
        repair_service=repair_service,
        export_service=export_service,
        batch_worker=batch_worker,
        batch_planner=batch_planner,
        colab_bridge=colab_bridge,
        http_fetcher=http_fetcher,
    )


def resolve_stream_adapter(source: str, container: AppContainer) -> PageSourceAdapter:
    """Resolve the appropriate streaming PageSourceAdapter for a URL, file, or folder."""
    low = source.strip().lower()
    if "anyflip.com/" in low:
        return AnyFlipStreamAdapter(fetcher=container.http_fetcher)
    if "fliphtml5.com/" in low:
        return FlipHtml5StreamAdapter(fetcher=container.http_fetcher)

    path = Path(source)
    if path.is_dir():
        return LocalDirStreamAdapter()
    if path.is_file():
        suf = path.suffix.lower()
        if suf == ".pdf":
            return PdfStreamAdapter()
        if suf == ".har":
            return HarStreamAdapter(fetcher=container.http_fetcher)
        if suf in {".html", ".htm"}:
            return SavedHtmlStreamAdapter(fetcher=container.http_fetcher)

    raise SourceAdapterError(f"Unsupported or missing source for v2 streaming: {source}")


async def fetch_and_build_searchable_pdf(
    container: AppContainer,
    source: str,
    output_pdf: Path,
    language: str = "en",
    resume: bool = True,
    optimize: bool = False,
    generate_toc: bool = False,
    save_ir_path: Path | None = None,
) -> dict[str, Any]:
    """Stream source pages through CascadeOcrService, assemble PDF, and inject GlyphlessFont."""
    adapter = resolve_stream_adapter(source, container)
    ckpt = DiskCheckpointStore(container.settings.cache_dir, job_key=f"{source}::{language}")
    glossary = load_glossary(container.settings.glossary_path)

    async def _download_bytes(url: str) -> bytes:
        return await container.http_fetcher.get_bytes(url)

    # Intercept streamed assets to cache raw page images when building a fresh PDF
    cached_image_pages: list[int] = []

    async def _caching_stream() -> Any:
        async for asset in adapter.stream_pages(source):
            assert isinstance(asset, StreamPageAsset)
            if asset.image_bytes is not None:
                await ckpt.save_page_asset(asset.page_number, asset.image_bytes)
            elif asset.local_path is not None:
                raw = await asyncio.to_thread(asset.local_path.read_bytes)
                await ckpt.save_page_asset(asset.page_number, raw)
            cached_image_pages.append(asset.page_number)
            yield asset

    orchestrator = StreamingPipelineOrchestrator(
        cascade_ocr=container.cascade_ocr,
        checkpoint_store=ckpt,
        downloader=_download_bytes,
        queue_maxsize=container.settings.queue_maxsize,
        ocr_concurrency=container.settings.ocr_concurrency,
        fetch_concurrency=container.settings.fetch_concurrency,
    )
    source_id = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    res: PipelineResult = await orchestrator.run_stream(
        _caching_stream(),
        source_id=source_id,
        language=language,
        resume=resume,
        glossary=glossary,
    )

    if save_ir_path is not None:
        await asyncio.to_thread(save_document_ir, res.document, save_ir_path)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="flip2pdf_fetch_") as td:
        raw_pdf = Path(td) / "base_images.pdf"

        def _assemble_base_pdf() -> None:
            pm: Any = pymupdf
            doc = pm.open()
            try:
                for pg_doc in res.document.pages:
                    img_bytes = asyncio.run(ckpt.load_page_asset(pg_doc.page_number))
                    if img_bytes is None:
                        continue
                    with Image.open(io.BytesIO(img_bytes)) as im:
                        rgb_buf = io.BytesIO()
                        im.convert("RGB").save(rgb_buf, format="JPEG", quality=92, subsampling=0)
                    page = doc.new_page(width=pg_doc.width_pt, height=pg_doc.height_pt)
                    page.insert_image(
                        pm.Rect(0, 0, pg_doc.width_pt, pg_doc.height_pt),
                        stream=rgb_buf.getvalue(),
                    )
                doc.save(str(raw_pdf), deflate=True)
            finally:
                doc.close()

        await asyncio.to_thread(_assemble_base_pdf)

        if optimize:
            staged_pdf = Path(td) / "with_text.pdf"
            await container.emitter.emit(raw_pdf, staged_pdf, res.document)
            opt_report = await container.optimizer.optimize(
                staged_pdf,
                output_pdf,
                options=OptimizeOptions(
                    deduplicate_images=True,
                    linearize=True,
                    generate_toc=generate_toc,
                ),
                document_ir=res.document,
            )
            emit_report = None
        else:
            emit_report = await container.emitter.emit(raw_pdf, output_pdf, res.document)
            opt_report = None

    return {
        "output_path": str(output_pdf.resolve()),
        "total_pages": res.total_pages,
        "resumed_pages": res.resumed_pages,
        "processed_pages": res.processed_pages,
        "failed_pages": list(res.failed_pages),
        "elapsed_seconds": res.elapsed_seconds,
        "emission": emit_report.model_dump() if emit_report else None,
        "optimize": opt_report.model_dump() if opt_report else None,
    }
