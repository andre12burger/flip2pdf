"""Offline unit tests for CascadeOcrService proving all 3 Rescue triggers and IoS dedup."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    RegionKind,
    TextProvenance,
    WordNode,
)
from flip2pdf.services.cascade_ocr import CascadeOcrService


class _FakeDetector:
    def __init__(self, boxes: tuple[BBox, ...]) -> None:
        self._boxes = boxes

    async def detect(self, image_rgb: NDArray[np.uint8]) -> tuple[BBox, ...]:
        return self._boxes


class _FakeLayout:
    def __init__(self, regions: tuple[LayoutRegion, ...]) -> None:
        self._regions = regions

    async def analyze(self, image_rgb: NDArray[np.uint8]) -> tuple[LayoutRegion, ...]:
        return self._regions


class _FakePrimaryRecognizer:
    def __init__(self, lines: tuple[LineNode, ...]) -> None:
        self._lines = lines

    async def recognize(
        self, image_rgb: NDArray[np.uint8], language: str = "en"
    ) -> tuple[LineNode, ...]:
        return self._lines


class _FakeRescueRecognizer:
    """Returns targeted replacement/recovered text depending on crop vertical band."""

    def __init__(self) -> None:
        self.calls = 0

    async def recognize(
        self, image_rgb: NDArray[np.uint8], language: str = "en"
    ) -> tuple[LineNode, ...]:
        raise NotImplementedError

    async def recognize_crop(
        self,
        crop_rgb: NDArray[np.uint8],
        crop_meta: object,
        language: str = "en",
    ) -> tuple[WordNode, ...]:
        from flip2pdf.repositories.ocr.crop_preprocessor import PreprocessedCrop

        assert isinstance(crop_meta, PreprocessedCrop)
        self.calls += 1
        cy = (crop_meta.crop_y0 + crop_meta.crop_y1) * 0.5
        if cy < 80:
            # Rescue uncovered DBNet modifier "+10"
            return (
                WordNode(
                    text="+10",
                    bbox=crop_meta.map_to_page(
                        4.0, 4.0, crop_meta.width - 4.0, crop_meta.height - 4.0
                    ),
                    confidence=0.97,
                    provenance=TextProvenance.OCR_RESCUE,
                ),
            )
        if cy < 150:
            # Fix low-confidence word
            return (
                WordNode(
                    text="Dragon",
                    bbox=crop_meta.map_to_page(
                        4.0, 4.0, crop_meta.width - 4.0, crop_meta.height - 4.0
                    ),
                    confidence=0.96,
                    provenance=TextProvenance.OCR_RESCUE,
                ),
            )
        # Fix suspicious WinRT token "@sabedoria" -> "sabedoria"
        return (
            WordNode(
                text="sabedoria",
                bbox=crop_meta.map_to_page(4.0, 4.0, crop_meta.width - 4.0, crop_meta.height - 4.0),
                confidence=0.95,
                provenance=TextProvenance.OCR_RESCUE,
            ),
        )


@pytest.mark.asyncio
async def test_cascade_triggers_all_three_rescue_paths_without_duplication() -> None:
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    dbnet = (
        BBox(x0=40, y0=40, x1=100, y1=60),  # Uncovered gap -> "+10"
        BBox(x0=40, y0=100, x1=180, y1=125),  # Covered by Pass 1 ("Red" + low-conf "Drag0n")
        BBox(x0=40, y0=180, x1=160, y1=205),  # Covered by WinRT-like suspicious "@sabedoria"
    )
    pass1 = (
        LineNode(
            bbox=BBox(x0=40, y0=100, x1=180, y1=125),
            words=(
                WordNode(
                    text="Red",
                    bbox=BBox(x0=40, y0=100, x1=85, y1=125),
                    confidence=0.99,
                    provenance=TextProvenance.OCR_PASS1,
                ),
                WordNode(
                    text="Drag0n",
                    bbox=BBox(x0=95, y0=100, x1=180, y1=125),
                    confidence=0.62,  # LOW_CONFIDENCE (< 0.85)
                    provenance=TextProvenance.OCR_PASS1,
                ),
            ),
        ),
        LineNode(
            bbox=BBox(x0=40, y0=180, x1=160, y1=205),
            words=(
                WordNode(
                    text="@sabedoria",
                    bbox=BBox(x0=40, y0=180, x1=160, y1=205),
                    confidence=None,  # SUSPICIOUS_TOKEN
                    provenance=TextProvenance.OCR_PASS1,
                ),
            ),
        ),
    )
    layout = (
        LayoutRegion(
            region_id="body_0",
            kind=RegionKind.BODY,
            reading_order=0,
            bbox=BBox(x0=0, y0=0, x1=400, y1=300),
        ),
    )

    rescue_rec = _FakeRescueRecognizer()
    service = CascadeOcrService(
        detector=_FakeDetector(dbnet),
        layout_analyzer=_FakeLayout(layout),
        primary_recognizer=_FakePrimaryRecognizer(pass1),
        rescue_recognizer=rescue_rec,
    )

    result = await service.process_page(
        img,
        page_number=1,
        width_pt=400.0,
        height_pt=300.0,
        language="pt-BR",
    )

    assert rescue_rec.calls == 3
    assert result.rescue_candidates_count == 3

    words = [w for reg in result.page.regions for ln in reg.lines for w in ln.words]
    texts = [w.text for w in words]
    assert texts == ["+10", "Red", "Dragon", "sabedoria"]
    assert "Drag0n" not in texts
    assert "@sabedoria" not in texts
    assert result.page.metrics.dbnet_box_recall_pct == 100.0
    assert result.page.metrics.rescue_words_added == 3
    assert result.page.metrics.residual_uncovered_boxes == 0
