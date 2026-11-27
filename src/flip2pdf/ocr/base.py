"""Base interface for OCR engines with OCRmyPDF-inspired image preprocessing."""

from abc import ABC, abstractmethod
from PIL import Image, ImageFilter, ImageOps
from flip2pdf.models import OcrLine


def preprocess_for_ocr(image: Image.Image, target_height: int) -> tuple[Image.Image, float]:
    """Scale and enhance contrast/sharpness on an OCR-only copy without altering the PDF image."""
    w, h = image.size
    if target_height > 0 and h != target_height:
        scale = target_height / float(h)
        new_w = max(1, int(round(w * scale)))
        work = image.resize((new_w, target_height), Image.Resampling.LANCZOS)
        inv_scale = w / float(new_w)
    else:
        work = image
        inv_scale = 1.0

    # Grayscale + gentle autocontrast + unsharp mask helps on textured parchment backgrounds & small footnotes
    gray = ImageOps.grayscale(work)
    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    sharpened = enhanced.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=3))
    return sharpened, inv_scale


class OcrBackend(ABC):
    """Abstract OCR backend returning line- and word-level bounding boxes in original pixel space."""

    name: str = "base"

    @abstractmethod
    def recognize(self, image: Image.Image, target_height: int = 2400) -> list[OcrLine]:
        """Run OCR on a PIL Image and return OcrLine items in original image coordinates."""
