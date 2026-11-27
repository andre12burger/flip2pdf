"""OCR backend factory with automatic OS selection and fallback."""

import sys
from flip2pdf.ocr.base import OcrBackend


class NoOpOcrBackend(OcrBackend):
    """Skips OCR when ocr_engine='none'."""

    name = "none"
    language = ""

    def recognize(self, image, target_height: int = 2400):
        return []


def create_ocr_backend(preferred: str = "auto", lang: str = "auto") -> OcrBackend:
    """Create the requested OCR backend or auto-select the fastest available one."""
    if preferred == "none":
        return NoOpOcrBackend()

    if preferred in {"auto", "winrt"} and sys.platform == "win32":
        try:
            from flip2pdf.ocr.winrt_ocr import WinRtOcrBackend

            return WinRtOcrBackend(lang=lang)
        except Exception:
            if preferred == "winrt":
                raise

    if preferred in {"auto", "rapidocr"}:
        try:
            from flip2pdf.ocr.rapid_ocr import RapidOcrBackend

            return RapidOcrBackend()
        except Exception:
            if preferred == "rapidocr":
                raise

    raise RuntimeError(
        "No OCR backend available. On Windows install winrt-* packages; on Linux/macOS install 'flip2pdf[ocr-fallback]'."
    )
