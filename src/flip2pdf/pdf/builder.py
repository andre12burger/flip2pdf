"""Searchable PDF builder: high-res page image + invisible text layer written as a raw content stream.

Text layer design (modeled after OCRmyPDF's hocrtransform):
- One uniform font size and baseline per OCR line, so viewers group each line coherently
  (per-word font sizes make PDF viewers break lines apart and skip words when selecting).
- Each word is positioned at its exact OCR x-coordinate and horizontally scaled (Tz) so the
  word plus its trailing space spans exactly up to the next word: selection highlights are
  continuous and aligned with the image, and copy/paste keeps proper spaces.
- Everything is emitted into a single content stream per page (one BT/ET block), which is much
  faster than thousands of individual insert_text() calls.
"""

import io
from pathlib import Path
import pymupdf
from PIL import Image
from flip2pdf.models import OcrLine, OcrWord

_FONT_NAME = "FOCR"
# Real Helvetica glyph metrics (pymupdf.get_text_length mis-measures non-ASCII such as û or ’).
_HELV = pymupdf.Font("helv")


def _pdf_string(text: str) -> tuple[str, str]:
    """Encode text as a WinAnsi PDF literal string; return (escaped_literal, decoded_text_for_metrics)."""
    raw = text.encode("cp1252", errors="replace")
    out = []
    for byte in raw:
        ch = chr(byte)
        if ch in "\\()":
            out.append("\\" + ch)
        elif 32 <= byte < 127:
            out.append(ch)
        else:
            out.append(f"\\{byte:03o}")
    return "".join(out), raw.decode("cp1252", errors="replace")


class PdfBuilder:
    """Builds a high-resolution PDF with an aligned invisible selectable text layer."""

    def __init__(
        self, title: str = "", author: str = "", target_width_pt: float = 612.0, quality: int = 92
    ) -> None:
        self._doc = pymupdf.open()
        self._title = title
        self._author = author
        self._target_width_pt = target_width_pt
        self._quality = quality
        self.total_lines = 0
        self._font_xref = self._doc.get_new_xref()
        self._doc.update_object(
            self._font_xref,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        )

    def _text_layer_ops(self, lines: list[OcrLine], scale: float, height_pt: float) -> list[str]:
        ops: list[str] = []
        for line in lines:
            tokens = [
                t
                for t in (line.words or [OcrWord(line.text, line.x, line.y, line.w, line.h)])
                if t.text.strip()
            ]
            if not tokens:
                continue
            line_h = max(2.0, line.h * scale)
            fontsize = max(3.0, line_h * 0.85)
            baseline_top = (line.y * scale) + line_h - line_h * 0.15
            pdf_y = height_pt - baseline_top
            ops.append(f"/{_FONT_NAME} {fontsize:.2f} Tf")

            for i, tok in enumerate(tokens):
                is_last = i == len(tokens) - 1
                word = tok.text.strip()
                x = tok.x * scale
                if is_last:
                    text = word
                    target_w = max(1.0, tok.w * scale)
                else:
                    text = word + " "
                    target_w = max(tok.w, tokens[i + 1].x - tok.x) * scale
                literal, decoded = _pdf_string(text)
                natural_w = _HELV.text_length(decoded, fontsize=fontsize)
                tz = 100.0 * target_w / natural_w if natural_w > 0 else 100.0
                tz = max(5.0, min(tz, 800.0))
                ops.append(f"{tz:.2f} Tz 1 0 0 1 {x:.2f} {pdf_y:.2f} Tm ({literal}) Tj")
            self.total_lines += 1
        return ops

    def add_page(self, image: Image.Image, lines: list[OcrLine]) -> None:
        """Append one page image and its aligned invisible OCR text layer."""
        w_px, h_px = image.size
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=self._quality, subsampling=0)

        scale = self._target_width_pt / float(w_px)
        height_pt = float(h_px) * scale
        page = self._doc.new_page(width=self._target_width_pt, height=height_pt)
        page.insert_image(
            pymupdf.Rect(0, 0, self._target_width_pt, height_pt), stream=buf.getvalue()
        )

        ops = self._text_layer_ops(lines, scale, height_pt)
        if not ops:
            return

        content = "q BT 3 Tr\n" + "\n".join(ops) + "\nET Q\n"
        stream_xref = self._doc.get_new_xref()
        self._doc.update_object(stream_xref, "<<>>")
        self._doc.update_stream(stream_xref, content.encode("ascii"))

        contents = page.get_contents() + [stream_xref]
        self._doc.xref_set_key(
            page.xref, "Contents", "[" + " ".join(f"{x} 0 R" for x in contents) + "]"
        )
        self._register_font(page.xref)

    def _register_font(self, page_xref: int) -> None:
        """Add /FOCR to the page's /Resources /Font dict, following indirect references."""
        doc = self._doc
        holder, prefix = page_xref, "Resources/"
        kind, val = doc.xref_get_key(page_xref, "Resources")
        if kind == "xref":
            holder, prefix = int(val.split()[0]), ""
        font_kind, font_val = doc.xref_get_key(holder, f"{prefix}Font")
        if font_kind == "xref":
            doc.xref_set_key(int(font_val.split()[0]), _FONT_NAME, f"{self._font_xref} 0 R")
        else:
            doc.xref_set_key(holder, f"{prefix}Font/{_FONT_NAME}", f"{self._font_xref} 0 R")

    def save(self, output_path: Path) -> float:
        """Finalize metadata, write PDF to disk, and return file size in MB."""
        if self._doc.page_count == 0:
            self._doc.close()
            raise ValueError("No pages were added to the PDF.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {}
        if self._title:
            meta["title"] = self._title
        if self._author:
            meta["author"] = self._author
        if meta:
            self._doc.set_metadata(meta)
        self._doc.save(str(output_path), deflate=True, garbage=3)
        self._doc.close()
        return output_path.stat().st_size / (1024 * 1024)
