"""Base interface for OCR engines."""

from abc import ABC, abstractmethod
from PIL import Image
from flip2pdf.models import OcrLine


def normalize_for_ocr(image: Image.Image, target_height: int) -> tuple[Image.Image, float]:
    """Scale image copy to target_height for optimal OCR speed and accuracy."""
    w, h = image.size
    if target_height <= 0 or h == target_height:
        return image, 1.0
    if 1000 <= h <= 2200:
        return image, 1.0
    scale = target_height / float(h)
    new_w = max(1, int(round(w * scale)))
    resized = image.resize((new_w, target_height), Image.Resampling.LANCZOS)
    return resized, (w / float(new_w))


class OcrBackend(ABC):
    """Abstract OCR backend returning line-level bounding boxes in original pixel space."""

    name: str = "base"

    @abstractmethod
    def recognize(self, image: Image.Image, target_height: int = 1800) -> list[OcrLine]:
        """Run OCR on a PIL Image and return OcrLine items in original image coordinates."""
