"""Async WinRT OCR recognizer adapter implementing the TextRecognizer Protocol."""

from __future__ import annotations

import asyncio
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from flip2pdf.domain.exceptions import OcrBackendError
from flip2pdf.domain.ir import BBox, LineNode, TextProvenance, WordNode


def _map_bcp47_language(language: str) -> str:
    low = language.strip().lower()
    if low.startswith("pt"):
        return "pt-BR"
    if low.startswith("en") or low == "auto":
        return "en-US"
    return language


class WinRtTextRecognizer:
    """Fast native Windows OCR recognizer returning WordNodes with confidence=None."""

    def __init__(self) -> None:
        self._backends: dict[str, Any] = {}

    def _get_backend(self, bcp47_lang: str) -> Any:
        if sys.platform != "win32":
            raise OcrBackendError("WinRtTextRecognizer is only available on Windows.")
        cached = self._backends.get(bcp47_lang)
        if cached is not None:
            return cached
        try:
            from flip2pdf.ocr.winrt_ocr import WinRtOcrBackend

            backend = WinRtOcrBackend(lang=bcp47_lang)
            self._backends[bcp47_lang] = backend
            return backend
        except Exception as exc:
            raise OcrBackendError(
                f"Failed to initialize WinRT OCR for language '{bcp47_lang}': {exc}"
            ) from exc

    def _recognize_sync(
        self,
        image_rgb: NDArray[np.uint8],
        language: str,
    ) -> tuple[LineNode, ...]:
        bcp47 = _map_bcp47_language(language)
        backend = self._get_backend(bcp47)
        pil_img = Image.fromarray(image_rgb, mode="RGB")
        h_px = image_rgb.shape[0]
        raw_lines = backend.recognize(pil_img, target_height=h_px)

        out_lines: list[LineNode] = []
        for ln in raw_lines:
            words: list[WordNode] = []
            for wd in ln.words:
                txt = wd.text.strip()
                if not txt:
                    continue
                words.append(
                    WordNode(
                        text=txt,
                        bbox=BBox(
                            x0=float(wd.x),
                            y0=float(wd.y),
                            x1=float(wd.x + wd.w),
                            y1=float(wd.y + wd.h),
                        ),
                        confidence=None,
                        provenance=TextProvenance.OCR_PASS1,
                    )
                )
            if words:
                out_lines.append(
                    LineNode(
                        words=tuple(words),
                        bbox=BBox(
                            x0=min(w.bbox.x0 for w in words),
                            y0=min(w.bbox.y0 for w in words),
                            x1=max(w.bbox.x1 for w in words),
                            y1=max(w.bbox.y1 for w in words),
                        ),
                    )
                )
        return tuple(out_lines)

    async def recognize(
        self,
        image_rgb: NDArray[np.uint8],
        language: str = "en",
    ) -> tuple[LineNode, ...]:
        """Recognize text lines and words asynchronously via Windows.Media.Ocr."""
        return await asyncio.to_thread(self._recognize_sync, image_rgb, language)
