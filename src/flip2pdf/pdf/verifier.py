"""PDF quality verification utility (resolution, text coverage, and integrity checks)."""

from dataclasses import dataclass
from pathlib import Path
import pymupdf


@dataclass(slots=True)
class VerifyReport:
    """Quality report for a generated or existing PDF."""

    pdf_path: str
    page_count: int
    size_mb: float
    pages_with_images: int
    pages_with_text: int
    empty_text_pages: list[int]
    min_image_width_px: int
    avg_image_width_px: int
    total_chars: int
    avg_chars_per_page: float
    status: str  # "OK" | "WARNING"
    warnings: list[str]
    sample_text: str


def verify_pdf(pdf_path: str | Path) -> VerifyReport:
    """Inspect a PDF for page integrity, image resolution, and selectable text coverage."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = pymupdf.open(path)
    try:
        page_count = doc.page_count
        pages_with_images = 0
        pages_with_text = 0
        empty_text_pages: list[int] = []
        image_widths: list[int] = []
        total_chars = 0
        sample_text = ""

        for idx in range(page_count):
            page = doc[idx]
            imgs = page.get_images(full=True)
            if imgs:
                pages_with_images += 1
                for img in imgs:
                    # img[2] is pixel width in PyMuPDF get_images(full=True)
                    if img[2] > 0:
                        image_widths.append(int(img[2]))

            txt = page.get_text().strip()
            if txt:
                pages_with_text += 1
                total_chars += len(txt)
                if not sample_text and len(txt) >= 40:
                    sample_text = txt[:300]
            else:
                empty_text_pages.append(idx + 1)

        if not sample_text and page_count > 0:
            for idx in range(page_count):
                t = doc[idx].get_text().strip()
                if t:
                    sample_text = t[:300]
                    break
    finally:
        doc.close()

    size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    min_w = min(image_widths) if image_widths else 0
    avg_w = int(sum(image_widths) / len(image_widths)) if image_widths else 0
    avg_chars = round(total_chars / max(1, page_count), 1)

    warnings: list[str] = []
    if page_count == 0:
        warnings.append("PDF has 0 pages.")
    if pages_with_text == 0:
        warnings.append("No selectable text found on any page.")
    if image_widths and min_w < 800:
        warnings.append(f"Low-resolution image detected (min width: {min_w}px).")
    if page_count > 0 and len(empty_text_pages) > page_count * 0.5:
        warnings.append(f"More than 50% of pages have no text ({len(empty_text_pages)}/{page_count}).")

    return VerifyReport(
        pdf_path=str(path.resolve()),
        page_count=page_count,
        size_mb=size_mb,
        pages_with_images=pages_with_images,
        pages_with_text=pages_with_text,
        empty_text_pages=empty_text_pages,
        min_image_width_px=min_w,
        avg_image_width_px=avg_w,
        total_chars=total_chars,
        avg_chars_per_page=avg_chars,
        status="WARNING" if warnings else "OK",
        warnings=warnings,
        sample_text=sample_text,
    )
