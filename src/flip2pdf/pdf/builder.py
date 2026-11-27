"""Searchable PDF builder using PyMuPDF with invisible aligned text layer."""

import io
from pathlib import Path
import pymupdf
from PIL import Image
from flip2pdf.models import OcrLine


class PdfBuilder:
    """Builds a high-resolution PDF with an aligned invisible selectable text layer."""

    def __init__(self, title: str = "", author: str = "", target_width_pt: float = 612.0, quality: int = 92) -> None:
        self._doc = pymupdf.open()
        self._title = title
        self._author = author
        self._target_width_pt = target_width_pt
        self._quality = quality
        self.total_lines = 0

    def add_page(self, image: Image.Image, lines: list[OcrLine]) -> None:
        """Append one page image and its aligned invisible OCR text lines."""
        w_px, h_px = image.size
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=self._quality, subsampling=0)
        img_bytes = buf.getvalue()

        scale = self._target_width_pt / float(w_px)
        height_pt = float(h_px) * scale
        page = self._doc.new_page(width=self._target_width_pt, height=height_pt)
        page.insert_image(pymupdf.Rect(0, 0, self._target_width_pt, height_pt), stream=img_bytes)

        for line in lines:
            text = line.text.strip()
            if not text:
                continue
            x_min = line.x * scale
            y_min = line.y * scale
            box_w = max(1.0, line.w * scale)
            box_h = max(2.0, line.h * scale)
            y_max = y_min + box_h

            fontsize = max(3.0, box_h * 0.85)
            text_len = pymupdf.get_text_length(text, fontname="helv", fontsize=fontsize)
            sx = (box_w / text_len) if text_len > 0 else 1.0
            sx = max(0.3, min(sx, 3.0))

            origin = pymupdf.Point(x_min, y_max - box_h * 0.15)
            page.insert_text(
                origin,
                text,
                fontsize=fontsize,
                fontname="helv",
                render_mode=3,
                morph=(origin, pymupdf.Matrix(sx, 1.0)),
            )
            self.total_lines += 1

    def save(self, output_path: Path) -> float:
        """Finalize metadata, write PDF to disk, and return file size in MB."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {}
        if self._title:
            meta["title"] = self._title
        if self._author:
            meta["author"] = self._author
        if meta:
            self._doc.set_metadata(meta)

        self._doc.save(str(output_path), deflate=True, garbage=3)
        page_count = self._doc.page_count
        self._doc.close()
        if page_count == 0:
            raise ValueError("No pages were added to the PDF.")
        return output_path.stat().st_size / (1024 * 1024)
