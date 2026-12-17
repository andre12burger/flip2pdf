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
    assert len(result.page.dbnet_boxes_pt) == 3


class _FakeBatchRescueRecognizer(_FakeRescueRecognizer):
    """Implements recognize_crops_batch to assert single batched Rescue dispatch."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_calls = 0
        self.last_batch_size = 0

    async def recognize_crops_batch(
        self,
        crops: list[tuple[NDArray[np.uint8], object]],
        language: str = "en",
    ) -> list[tuple[WordNode, ...]]:
        self.batch_calls += 1
        self.last_batch_size = len(crops)
        out: list[tuple[WordNode, ...]] = []
        for crop_rgb, crop_meta in crops:
            out.append(await self.recognize_crop(crop_rgb, crop_meta, language=language))
        return out


@pytest.mark.asyncio
async def test_cascade_dispatches_rescue_crops_in_single_batch() -> None:
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    dbnet = (
        BBox(x0=40, y0=40, x1=100, y1=60),
        BBox(x0=40, y0=100, x1=180, y1=125),
    )
    layout = (
        LayoutRegion(
            region_id="body_0",
            kind=RegionKind.BODY,
            reading_order=0,
            bbox=BBox(x0=0, y0=0, x1=400, y1=300),
        ),
    )
    batch_rec = _FakeBatchRescueRecognizer()
    service = CascadeOcrService(
        detector=_FakeDetector(dbnet),
        layout_analyzer=_FakeLayout(layout),
        primary_recognizer=_FakePrimaryRecognizer(()),
        rescue_recognizer=batch_rec,
    )

    result = await service.process_page(
        img,
        page_number=1,
        width_pt=400.0,
        height_pt=300.0,
        language="en",
    )
    assert batch_rec.batch_calls == 1
    assert batch_rec.last_batch_size == 2
    assert len(result.page.dbnet_boxes_pt) == 2


@pytest.mark.asyncio
async def test_onnx_recognizer_crops_batch_uses_rapidocr_recognize_txt() -> None:
    from types import SimpleNamespace

    from flip2pdf.repositories.ocr.crop_preprocessor import PreprocessedCrop
    from flip2pdf.repositories.ocr.onnx_recognizer import OnnxLatinTextRecognizer

    class _FakeRapidEngine:
        def __init__(self) -> None:
            self.batch_calls = 0

        def recognize_txt(self, imgs: list[NDArray[np.uint8]]) -> SimpleNamespace:
            self.batch_calls += 1
            return SimpleNamespace(
                txts=[f"TOK_{i}" for i in range(len(imgs))],
                scores=[0.95 for _ in imgs],
            )

    rec = OnnxLatinTextRecognizer(use_directml=False, device="cpu", rec_batch_num=16)
    fake_engine = _FakeRapidEngine()
    rec._engines["en"] = fake_engine

    crops = [
        (
            np.full((48, 80, 3), 255, dtype=np.uint8),
            PreprocessedCrop(
                crop_x0=10 + i * 100,
                crop_y0=20,
                crop_x1=90 + i * 100,
                crop_y1=68,
                scale_x=1.0,
                scale_y=1.0,
                inverted=False,
                width=80,
                height=48,
            ),
        )
        for i in range(3)
    ]

    results = await rec.recognize_crops_batch(crops, language="en")
    assert fake_engine.batch_calls == 1
    assert [res[0].text for res in results] == ["TOK_0", "TOK_1", "TOK_2"]
    assert results[1][0].bbox.x0 == pytest.approx(110.0)


@pytest.mark.asyncio
async def test_onnx_recognizer_mixed_tall_and_compact_preserves_index_order() -> None:
    """Interleaved [compact, tall >110px, empty compact] must return at exact original indices."""
    from types import SimpleNamespace

    from flip2pdf.repositories.ocr.crop_preprocessor import PreprocessedCrop
    from flip2pdf.repositories.ocr.onnx_recognizer import OnnxLatinTextRecognizer

    class _FakeMixedRapidEngine:
        def __init__(self) -> None:
            self.det_calls = 0
            self.batch_calls = 0

        def __call__(self, img: NDArray[np.uint8], **kwargs: object) -> SimpleNamespace:
            self.det_calls += 1
            return SimpleNamespace(
                boxes=[[[4.0, 10.0], [70.0, 10.0], [70.0, 40.0], [4.0, 40.0]]],
                txts=["TALL_LINE"],
                scores=[0.96],
                word_results=[
                    [("TALL_LINE", 0.96, [[4.0, 10.0], [70.0, 10.0], [70.0, 40.0], [4.0, 40.0]])]
                ],
            )

        def recognize_txt(self, imgs: list[NDArray[np.uint8]]) -> SimpleNamespace:
            self.batch_calls += 1
            assert len(imgs) == 2
            return SimpleNamespace(txts=["FIRST_COMPACT", "   "], scores=[0.94, 0.12])

    rec = OnnxLatinTextRecognizer(use_directml=False, device="cpu", rec_batch_num=16)
    fake_engine = _FakeMixedRapidEngine()
    rec._engines["en"] = fake_engine

    crops = [
        (
            np.full((48, 80, 3), 255, dtype=np.uint8),
            PreprocessedCrop(
                crop_x0=10,
                crop_y0=20,
                crop_x1=90,
                crop_y1=68,
                scale_x=1.0,
                scale_y=1.0,
                inverted=False,
                width=80,
                height=48,
            ),
        ),
        (
            np.full((140, 100, 3), 255, dtype=np.uint8),
            PreprocessedCrop(
                crop_x0=200,
                crop_y0=100,
                crop_x1=300,
                crop_y1=240,
                scale_x=1.0,
                scale_y=1.0,
                inverted=False,
                width=100,
                height=140,
            ),
        ),
        (
            np.full((52, 70, 3), 255, dtype=np.uint8),
            PreprocessedCrop(
                crop_x0=400,
                crop_y0=300,
                crop_x1=470,
                crop_y1=352,
                scale_x=1.0,
                scale_y=1.0,
                inverted=False,
                width=70,
                height=52,
            ),
        ),
    ]

    results = await rec.recognize_crops_batch(crops, language="en")
    assert fake_engine.det_calls == 1
    assert fake_engine.batch_calls == 1
    assert len(results) == 3
    assert results[0][0].text == "FIRST_COMPACT"
    assert results[0][0].bbox.x0 == pytest.approx(10.0)
    assert results[1][0].text == "TALL_LINE"
    assert results[1][0].bbox.x0 == pytest.approx(204.0)
    assert results[2] == ()
