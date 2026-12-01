"""Bounded producer-consumer streaming pipeline with DirectML semaphore & checkpointing."""

from __future__ import annotations

import asyncio
import io
import time
from collections.abc import AsyncIterator, Awaitable, Callable

import numpy as np
import structlog
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.domain.ir import DocumentIR, PageClass, PageDocument, StripMode
from flip2pdf.repositories.checkpoint_store import DiskCheckpointStore
from flip2pdf.repositories.interfaces import StreamPageAsset
from flip2pdf.services.cascade_ocr import CascadeOcrService
from flip2pdf.services.text_postprocessor import (
    align_region_with_reference,
    postprocess_spelling,
)

logger = structlog.get_logger(__name__)

AssetDownloader = Callable[[str], Awaitable[bytes]]


class PipelineResult(BaseModel):
    """Summary returned after streaming a full document through CascadeOcrService."""

    model_config = ConfigDict(frozen=True)

    document: DocumentIR
    total_pages: int = Field(..., ge=0)
    resumed_pages: int = Field(..., ge=0)
    processed_pages: int = Field(..., ge=0)
    failed_pages: tuple[int, ...] = ()
    elapsed_seconds: float = Field(..., ge=0.0)


def _decode_image_rgb(raw_bytes: bytes) -> NDArray[np.uint8]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


class StreamingPipelineOrchestrator:
    """Streams pages via bounded queue (O(1) RAM) and serializes GPU OCR via semaphore."""

    def __init__(
        self,
        cascade_ocr: CascadeOcrService,
        checkpoint_store: DiskCheckpointStore | None = None,
        downloader: AssetDownloader | None = None,
        queue_maxsize: int = 8,
        ocr_concurrency: int = 1,
        fetch_concurrency: int = 6,
        target_width_pt: float = 612.0,
    ) -> None:
        self._cascade_ocr = cascade_ocr
        self._checkpoint_store = checkpoint_store
        self._downloader = downloader
        self._queue_maxsize = max(1, queue_maxsize)
        self._ocr_concurrency = max(1, ocr_concurrency)
        self._fetch_concurrency = max(1, fetch_concurrency)
        self._target_width_pt = target_width_pt

    async def _resolve_bytes(self, asset: StreamPageAsset) -> bytes:
        if asset.image_bytes is not None:
            return asset.image_bytes
        if asset.local_path is not None:
            return await asyncio.to_thread(asset.local_path.read_bytes)
        if asset.source_url is not None and self._downloader is not None:
            if self._checkpoint_store is not None:
                cached = await self._checkpoint_store.load_page_asset(asset.page_number)
                if cached is not None:
                    return cached
            raw = await self._downloader(asset.source_url)
            if self._checkpoint_store is not None:
                await self._checkpoint_store.save_page_asset(asset.page_number, raw)
            return raw
        raise ValueError(f"StreamPageAsset {asset.page_number} has no bytes, path, or downloader.")

    async def run_stream(
        self,
        pages: AsyncIterator[StreamPageAsset],
        source_id: str,
        title: str = "",
        language: str = "en",
        resume: bool = True,
        glossary: frozenset[str] = frozenset(),
    ) -> PipelineResult:
        """Consume lazy StreamPageAsset stream with bounded RAM and optional checkpoint resume."""
        t0 = time.perf_counter()
        queue: asyncio.Queue[StreamPageAsset | None] = asyncio.Queue(maxsize=self._queue_maxsize)
        ocr_sem = asyncio.Semaphore(self._ocr_concurrency)
        fetch_sem = asyncio.Semaphore(self._fetch_concurrency)

        completed_pages: dict[int, PageDocument] = {}
        failed_pages: list[int] = []
        resumed_count = 0
        processed_count = 0
        seen_total = 0

        async def _fetch_asset(asset: StreamPageAsset) -> StreamPageAsset:
            async with fetch_sem:
                raw = await self._resolve_bytes(asset)
            return asset.model_copy(update={"image_bytes": raw})

        async def _producer() -> None:
            nonlocal seen_total, resumed_count
            pending_fetches: dict[asyncio.Task[StreamPageAsset], int] = {}
            try:
                async for asset in pages:
                    seen_total += 1
                    if resume and self._checkpoint_store is not None:
                        cached_ir = await self._checkpoint_store.load_page_ir(asset.page_number)
                        if cached_ir is not None:
                            completed_pages[asset.page_number] = cached_ir
                            resumed_count += 1
                            continue

                    if (
                        asset.image_bytes is None
                        and asset.local_path is None
                        and asset.source_url is not None
                    ):
                        task = asyncio.create_task(_fetch_asset(asset))
                        pending_fetches[task] = asset.page_number
                        while len(pending_fetches) >= self._fetch_concurrency:
                            done, _ = await asyncio.wait(
                                pending_fetches.keys(),
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            for fin in done:
                                pg_num = pending_fetches.pop(fin)
                                try:
                                    await queue.put(fin.result())
                                except Exception as exc:
                                    logger.warning(
                                        "page_fetch_failed",
                                        page_number=pg_num,
                                        error=str(exc),
                                    )
                                    failed_pages.append(pg_num)
                    else:
                        await queue.put(asset)

                while pending_fetches:
                    done, _ = await asyncio.wait(
                        pending_fetches.keys(),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for fin in done:
                        pg_num = pending_fetches.pop(fin)
                        try:
                            await queue.put(fin.result())
                        except Exception as exc:
                            logger.warning(
                                "page_fetch_failed",
                                page_number=pg_num,
                                error=str(exc),
                            )
                            failed_pages.append(pg_num)
            finally:
                for task in pending_fetches:
                    task.cancel()
                for _ in range(self._ocr_concurrency):
                    await queue.put(None)

        async def _consumer() -> None:
            nonlocal processed_count
            while True:
                item = await queue.get()
                if item is None:
                    queue.task_done()
                    break
                try:
                    raw_bytes = await self._resolve_bytes(item)
                    img_rgb = await asyncio.to_thread(_decode_image_rgb, raw_bytes)
                    h_px, w_px = img_rgb.shape[:2]
                    width_pt = self._target_width_pt
                    height_pt = width_pt * (float(h_px) / float(max(1, w_px)))

                    async with ocr_sem:
                        cascade_res = await self._cascade_ocr.process_page(
                            image_rgb=img_rgb,
                            page_number=item.page_number,
                            width_pt=width_pt,
                            height_pt=height_pt,
                            language=language,
                            page_class=PageClass.IMAGE_ONLY,
                            strip_mode=StripMode.NONE,
                        )

                    page_doc = cascade_res.page
                    if item.reference_text:
                        aligned_regs = []
                        for reg in page_doc.regions:
                            aligned_reg, _ = align_region_with_reference(reg, item.reference_text)
                            aligned_regs.append(aligned_reg)
                        page_doc = page_doc.model_copy(update={"regions": tuple(aligned_regs)})
                    else:
                        page_doc, _ = postprocess_spelling(
                            page_doc,
                            language=language,
                            glossary=glossary,
                        )

                    if self._checkpoint_store is not None:
                        await self._checkpoint_store.save_page_ir(page_doc)

                    completed_pages[item.page_number] = page_doc
                    processed_count += 1
                except Exception as exc:
                    logger.warning(
                        "page_ocr_failed",
                        page_number=item.page_number,
                        error=str(exc),
                    )
                    failed_pages.append(item.page_number)
                finally:
                    queue.task_done()

        producer_task = asyncio.create_task(_producer())
        consumer_tasks = [asyncio.create_task(_consumer()) for _ in range(self._ocr_concurrency)]
        await asyncio.gather(producer_task, *consumer_tasks)

        ordered_pages = tuple(completed_pages[p] for p in sorted(completed_pages))
        document = DocumentIR(
            source_id=source_id,
            title=title,
            language=language,
            pages=ordered_pages,
        )
        return PipelineResult(
            document=document,
            total_pages=seen_total,
            resumed_pages=resumed_count,
            processed_pages=processed_count,
            failed_pages=tuple(sorted(failed_pages)),
            elapsed_seconds=round(time.perf_counter() - t0, 2),
        )
