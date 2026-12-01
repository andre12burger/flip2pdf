"""PDF quality verification utility (resolution, text coverage, and integrity checks)."""

from dataclasses import dataclass, field
from pathlib import Path
import pymupdf


@dataclass(slots=True)
class PageStats:
    """Per-page audit metrics for spreadsheet/CSV export."""

    page_num: int
    width_px: int
    chars: int
    words: int
    lines: int
    suggested_status: str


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
    has_toc: bool
    total_chars: int
    total_words: int
    avg_chars_per_page: float
    status: str  # "OK" | "WARNING"
    warnings: list[str]
    sample_text: str


def inspect_pdf_pages(pdf_path: str | Path, anomalies_only: bool = False) -> list[PageStats]:
    """Return per-page image width, char count, word count, and line count."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = pymupdf.open(path)
    stats: list[PageStats] = []
    try:
        for idx in range(doc.page_count):
            page = doc[idx]
            imgs = page.get_images(full=True)
            width_px = max((int(img[2]) for img in imgs if img[2] > 0), default=0)
            txt = page.get_text().strip()
            chars = len(txt)
            words = len(page.get_text("words"))
            lines = len(txt.splitlines()) if txt else 0
            if idx == 0 or chars < 80:
                status = "Cover / Map"
            elif chars < 1200:
                status = "Partial / Low Text"
            else:
                status = "Verified OK"
            if anomalies_only and status == "Verified OK":
                continue
            stats.append(PageStats(idx + 1, width_px, chars, words, lines, status))
    finally:
        doc.close()
    return stats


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
        total_words = 0
        sample_text = ""
        has_toc = bool(doc.get_toc(simple=True))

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
                total_words += len(page.get_text("words"))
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
        warnings.append(
            f"More than 50% of pages have no text ({len(empty_text_pages)}/{page_count})."
        )

    return VerifyReport(
        pdf_path=str(path.resolve()),
        page_count=page_count,
        size_mb=size_mb,
        pages_with_images=pages_with_images,
        pages_with_text=pages_with_text,
        empty_text_pages=empty_text_pages,
        min_image_width_px=min_w,
        avg_image_width_px=avg_w,
        has_toc=has_toc,
        total_chars=total_chars,
        total_words=total_words,
        avg_chars_per_page=avg_chars,
        status="WARNING" if warnings else "OK",
        warnings=warnings,
        sample_text=sample_text,
    )
