"""Async DBNet text-polygon detector backed by ONNX DirectML / CPU."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from numpy.typing import NDArray

from flip2pdf.domain.exceptions import OcrBackendError
from flip2pdf.domain.ir import BBox
from flip2pdf.repositories.ocr.onnx_runtime import DevicePreference, resolve_rapid_engine_flags


def is_dark_background(
    image_rgb: NDArray[np.uint8],
    bbox: BBox,
    threshold: float = 115.0,
) -> bool:
    """Return True when the median pixel luminance inside bbox indicates a dark background."""
    h_img, w_img = image_rgb.shape[:2]
    x0 = max(0, int(bbox.x0))
    y0 = max(0, int(bbox.y0))
    x1 = min(w_img, int(bbox.x1))
    y1 = min(h_img, int(bbox.y1))
    if x1 <= x0 or y1 <= y0:
        return False
    patch = image_rgb[y0:y1, x0:x1]
    lum = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    return float(np.median(lum)) < threshold


class DbNetTextDetector:
    """Lazy-loaded ONNX DBNet text detector implementing the TextDetector Protocol."""

    def __init__(
        self,
        use_directml: bool = True,
        limit_side_len: int = 960,
        device: DevicePreference = "auto",
    ) -> None:
        self._use_directml = use_directml
        self._limit_side_len = limit_side_len
        self._device: DevicePreference = device
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        use_cuda, use_dml = resolve_rapid_engine_flags(
            device=self._device,
            use_directml=self._use_directml,
        )
        try:
            from rapidocr import ModelType, OCRVersion, RapidOCR

            self._engine = RapidOCR(
                params={
                    "EngineConfig.onnxruntime.use_cuda": use_cuda,
                    "EngineConfig.onnxruntime.use_dml": use_dml,
                    "Det.ocr_version": OCRVersion.PPOCRV4,
                    "Det.model_type": ModelType.MOBILE,
                    "Det.limit_side_len": self._limit_side_len,
                    "Global.use_det": True,
                    "Global.use_cls": False,
                    "Global.use_rec": False,
                }
            )
            return self._engine
        except ImportError:
            pass

        try:
            from rapidocr_onnxruntime import RapidOCR as RapidLegacy

            self._engine = RapidLegacy(det_use_cuda=use_cuda, det_use_dml=use_dml)
            return self._engine
        except Exception as exc:
            raise OcrBackendError(f"Failed to initialize DBNet text detector: {exc}") from exc

    def _detect_quads_sync(
        self, image_rgb: NDArray[np.uint8]
    ) -> tuple[tuple[BBox, tuple[tuple[float, float], ...]], ...]:
        engine = self._get_engine()
        res = engine(image_rgb, use_det=True, use_cls=False, use_rec=False)

        raw_boxes: Any
        if hasattr(res, "boxes"):
            raw_boxes = res.boxes
        elif isinstance(res, tuple):
            raw_boxes = res[0]
        else:
            raw_boxes = res

        if raw_boxes is None:
            return ()

        results: list[tuple[BBox, tuple[tuple[float, float], ...]]] = []
        for poly in raw_boxes:
            if len(poly) < 4:
                continue
            pts = tuple((float(pt[0]), float(pt[1])) for pt in poly[:4])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            if x1 > x0 and y1 > y0:
                results.append((BBox(x0=x0, y0=y0, x1=x1, y1=y1), pts))
        return tuple(results)

    def _detect_sync(self, image_rgb: NDArray[np.uint8]) -> tuple[BBox, ...]:
        return tuple(bbox for bbox, _ in self._detect_quads_sync(image_rgb))

    async def detect(self, image_rgb: NDArray[np.uint8]) -> tuple[BBox, ...]:
        """Detect text-line bounding boxes in page pixel coordinates."""
        return await asyncio.to_thread(self._detect_sync, image_rgb)

    async def detect_quads(
        self, image_rgb: NDArray[np.uint8]
    ) -> tuple[tuple[BBox, tuple[tuple[float, float], ...]], ...]:
        """Detect text-line bounding boxes paired with their 4-point polygon quads."""
        return await asyncio.to_thread(self._detect_quads_sync, image_rgb)
