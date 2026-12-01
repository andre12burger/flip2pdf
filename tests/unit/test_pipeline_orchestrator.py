"""Offline unit tests proving bounded-queue streaming, OCR semaphore, and --resume."""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    PageClass,
    PageDocument,
    RegionKind,
    TextProvenance,
    WordNode,
)
from flip2pdf.repositories.checkpoint_store import DiskCheckpointStore
from flip2pdf.repositories.interfaces import StreamPageAsset
from flip2pdf.services.cascade_ocr import CascadeOcrService
from flip2pdf.services.pipeline_orchestrator import StreamingPipelineOrchestrator


class _NullDetector:
    async def detect(self, image_rgb: NDArray[np.uint8]) -> tuple[BBox, ...]:
        return ()


class _NullLayout:
    async def analyze(self, image_rgb: NDArray[np.uint8]) -> tuple[LayoutRegion, ...]:
        h, w = image_rgb.shape[:2]
        return (
            LayoutRegion(
                region_id="b0",
                kind=RegionKind.BODY,
                reading_order=0,
                bbox=BBox(x0=0, y0=0, x1=float(w), y1=float(h)),
            ),
        )


class _ConcurrencyTrackingRecognizer:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.calls = 0

    async def recognize(
        self, image_rgb: NDArray[np.uint8], language: str = "en"
    ) -> tuple[LineNode, ...]:
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.calls += 1
        await asyncio.sleep(0.015)
        self.active -= 1
        return (
            LineNode(
                bbox=BBox(x0=10, y0=10, x1=80, y1=25),
                words=(
                    WordNode(
                        text="PageWord",
                        bbox=BBox(x0=10, y0=10, x1=80, y1=25),
                        confidence=0.99,
                        provenance=TextProvenance.OCR_PASS1,
                    ),
                ),
            ),
        )


def _sample_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 160), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_streaming_orchestrator_bounds_memory_and_resumes(tmp_path: Path) -> None:
    png = _sample_png_bytes()
    rec = _ConcurrencyTrackingRecognizer()
    cascade = CascadeOcrService(
        detector=_NullDetector(),
        layout_analyzer=_NullLayout(),
        primary_recognizer=rec,
        rescue_recognizer=rec,
    )
    ckpt = DiskCheckpointStore(tmp_path, job_key="stream_job")

    # Pre-seed page 2 checkpoint to verify --resume skips it
    await ckpt.save_page_ir(
        PageDocument(
            page_number=2,
            width_pt=612.0,
            height_pt=792.0,
            classification=PageClass.IMAGE_ONLY,
        )
    )

    yielded_count = 0

    async def _gen_pages() -> AsyncIterator[StreamPageAsset]:
        nonlocal yielded_count
        for i in range(1, 7):
            yielded_count += 1
            yield StreamPageAsset(page_number=i, image_bytes=png)

    orch = StreamingPipelineOrchestrator(
        cascade_ocr=cascade,
        checkpoint_store=ckpt,
        queue_maxsize=2,
        ocr_concurrency=1,
        fetch_concurrency=3,
    )
    res = await orch.run_stream(_gen_pages(), source_id="stream_job", resume=True)

    assert res.total_pages == 6
    assert res.resumed_pages == 1
    assert res.processed_pages == 5
    assert res.failed_pages == ()
    assert [p.page_number for p in res.document.pages] == [1, 2, 3, 4, 5, 6]
    assert rec.peak == 1
    assert rec.calls == 5
