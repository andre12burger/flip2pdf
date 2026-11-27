"""Base interface for OCR engines."""

from abc import ABC, abstractmethod
from PIL import Image
from flip2pdf.models import OcrLine


def preprocess_for_ocr(image: Image.Image, target_height: int) -> tuple[Image.Image, float]:
    """Scale an OCR-only RGB copy to target_height without altering the PDF image."""
    w, h = image.size
    if target_height > 0 and h != target_height:
        scale = target_height / float(h)
        new_w = max(1, int(round(w * scale)))
        work = image.resize((new_w, target_height), Image.Resampling.LANCZOS)
        inv_scale = w / float(new_w)
    else:
        work = image
        inv_scale = 1.0
    return work, inv_scale


class OcrBackend(ABC):
    """Abstract OCR backend returning line- and word-level bounding boxes in original pixel space."""

    name: str = "base"

    @abstractmethod
    def recognize(self, image: Image.Image, target_height: int = 2400) -> list[OcrLine]:
        """Run OCR on a PIL Image and return OcrLine items in original image coordinates."""
