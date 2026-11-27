"""Cross-platform RapidOCR (ONNX) fallback backend."""

import numpy as np
from PIL import Image
from flip2pdf.models import OcrLine
from flip2pdf.ocr.base import OcrBackend, preprocess_for_ocr


class RapidOcrBackend(OcrBackend):
    """Cross-platform OCR backend powered by rapidocr-onnxruntime."""

    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._ocr = RapidOCR()

    def recognize(self, image: Image.Image, target_height: int = 2400) -> list[OcrLine]:
        scaled_img, inv_scale = preprocess_for_ocr(image, target_height)
        rgb = np.array(scaled_img.convert("RGB"))
        res, _ = self._ocr(rgb)
        lines: list[OcrLine] = []
        for box, text, _score in (res or []):
            if not text or not text.strip():
                continue
            xs = [p[0] * inv_scale for p in box]
            ys = [p[1] * inv_scale for p in box]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            lines.append(
                OcrLine(
                    text=text,
                    x=x0,
                    y=y0,
                    w=max(1.0, x1 - x0),
                    h=max(2.0, y1 - y0),
                )
            )
        return lines
