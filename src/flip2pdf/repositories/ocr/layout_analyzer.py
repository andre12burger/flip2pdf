"""Layout analyzer implementations (PP_DOC_LAYOUTV2 ONNX + offline heuristic fallback)."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import structlog
from numpy.typing import NDArray

from flip2pdf.domain.exceptions import OcrBackendError
from flip2pdf.domain.ir import BBox, LayoutRegion, RegionKind
from flip2pdf.repositories.ocr.onnx_runtime import DevicePreference, resolve_rapid_engine_flags

logger = structlog.get_logger(__name__)

_LABEL_TO_KIND: dict[str, RegionKind] = {
    "doc_title": RegionKind.TITLE,
    "title": RegionKind.TITLE,
    "paragraph_title": RegionKind.SECTION_HEADING,
    "section_heading": RegionKind.SECTION_HEADING,
    "text": RegionKind.BODY,
    "abstract": RegionKind.BODY,
    "content": RegionKind.BODY,
    "reference": RegionKind.BODY,
    "reference_content": RegionKind.BODY,
    "aside_text": RegionKind.SIDEBAR,
    "sidebar": RegionKind.SIDEBAR,
    "table": RegionKind.TABLE,
    "image": RegionKind.FIGURE,
    "figure": RegionKind.FIGURE,
    "chart": RegionKind.FIGURE,
    "seal": RegionKind.FIGURE,
    "figure_title": RegionKind.CAPTION,
    "caption": RegionKind.CAPTION,
    "header": RegionKind.HEADER,
    "header_image": RegionKind.HEADER,
    "footer": RegionKind.FOOTER,
    "footer_image": RegionKind.FOOTER,
    "footnote": RegionKind.FOOTER,
    "vision_footnote": RegionKind.FOOTER,
    "number": RegionKind.FOOTER,
}


def map_layout_label(label: str) -> RegionKind:
    """Map PP_DOC_LAYOUTV2 / DocLayout class labels into RegionKind."""
    return _LABEL_TO_KIND.get(label.strip().lower(), RegionKind.UNKNOWN)


class HeuristicLayoutAnalyzer:
    """Offline zero-weight fallback returning a single full-page BODY container."""

    async def analyze(self, image_rgb: NDArray[np.uint8]) -> tuple[LayoutRegion, ...]:
        """Return a single full-page BODY LayoutRegion covering the entire image."""
        h_px, w_px = image_rgb.shape[:2]
        return (
            LayoutRegion(
                region_id="fallback_body_0",
                kind=RegionKind.BODY,
                reading_order=0,
                bbox=BBox(x0=0.0, y0=0.0, x1=float(w_px), y1=float(h_px)),
            ),
        )


class RapidLayoutAnalyzer:
    """Lazy-loaded ONNX layout analyzer backed by rapid_layout PP_DOC_LAYOUTV2."""

    def __init__(
        self,
        use_directml: bool = True,
        conf_thresh: float = 0.45,
        fallback_on_error: bool = True,
        device: DevicePreference = "auto",
    ) -> None:
        self._use_directml = use_directml
        self._conf_thresh = conf_thresh
        self._fallback_on_error = fallback_on_error
        self._device: DevicePreference = device
        self._engine: Any = None
        self._fallback = HeuristicLayoutAnalyzer()

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        use_cuda, use_dml = resolve_rapid_engine_flags(
            device=self._device,
            use_directml=self._use_directml,
        )
        from rapid_layout import ModelType, RapidLayout
        from rapid_layout.utils.typings import RapidLayoutInput

        cfg = RapidLayoutInput(
            model_type=ModelType.PP_DOC_LAYOUTV2,
            engine_cfg={"use_cuda": use_cuda, "use_dml": use_dml},
            conf_thresh=self._conf_thresh,
        )
        self._engine = RapidLayout(cfg=cfg)
        return self._engine

    def _analyze_sync(self, image_rgb: NDArray[np.uint8]) -> tuple[LayoutRegion, ...]:
        engine = self._get_engine()
        out = engine(image_rgb)
        raw_boxes = getattr(out, "boxes", None)
        raw_class_names = getattr(out, "class_names", None)
        boxes = list(raw_boxes) if raw_boxes is not None else []
        class_names = list(raw_class_names) if raw_class_names is not None else []

        regions: list[LayoutRegion] = []
        for idx, (box, cname) in enumerate(zip(boxes, class_names, strict=True)):
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if x1 <= x0 or y1 <= y0:
                continue
            regions.append(
                LayoutRegion(
                    region_id=f"layout_{idx}",
                    kind=map_layout_label(str(cname)),
                    reading_order=idx,
                    bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
                )
            )
        return tuple(regions)

    async def analyze(self, image_rgb: NDArray[np.uint8]) -> tuple[LayoutRegion, ...]:
        """Segment page image into typed LayoutRegions, falling back cleanly if configured."""
        try:
            regions = await asyncio.to_thread(self._analyze_sync, image_rgb)
            if regions:
                return regions
            return await self._fallback.analyze(image_rgb)
        except Exception as exc:
            if self._fallback_on_error:
                logger.warning("rapid_layout_fallback", error=str(exc))
                return await self._fallback.analyze(image_rgb)
            raise OcrBackendError(f"Layout analysis failed: {exc}") from exc
