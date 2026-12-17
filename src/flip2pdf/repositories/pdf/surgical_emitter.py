"""Surgical lossless PDF emitter writing shared Type0 GlyphlessFont 3 Tr layers."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pikepdf

from flip2pdf.domain.exceptions import PdfStripError
from flip2pdf.domain.ir import (
    DocumentIR,
    PageClass,
    PageDocument,
    StripMode,
    TextProvenance,
    WordNode,
)
from flip2pdf.repositories.interfaces import EmissionReport
from flip2pdf.repositories.pdf.glyphless_font import (
    GLYPHLESS_DEFAULT_WIDTH,
    GLYPHLESS_FONT_RESOURCE_NAME,
    SharedGlyphlessFontBuilder,
)
from flip2pdf.repositories.pdf.text_stripper import collect_image_hashes, strip_page_text


def vis_to_raw_tm(
    vx: float,
    vy_base: float,
    angle_deg: float,
    rotation_deg: int,
    cx0: float,
    cy0: float,
    cx1: float,
    cy1: float,
) -> tuple[float, float, float, float, float, float]:
    """Map visual top-down coordinates and angle to PDF raw content-stream Tm matrix."""
    rad = math.radians(angle_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx_up, vy_up = math.sin(rad), -math.cos(rad)
    rot = rotation_deg % 360

    if rot == 0:
        px, py = cx0 + vx, cy1 - vy_base
        a, b, c, d = ux, -uy, vx_up, -vy_up
    elif rot == 90:
        px, py = cx0 + vy_base, cy0 + vx
        a, b, c, d = uy, ux, vy_up, vx_up
    elif rot == 180:
        px, py = cx1 - vx, cy0 + vy_base
        a, b, c, d = -ux, uy, -vx_up, vy_up
    elif rot == 270:
        px, py = cx1 - vy_base, cy1 - vx
        a, b, c, d = -uy, -ux, -vy_up, -vx_up
    else:
        raise ValueError(f"Unsupported PDF page /Rotate value: {rotation_deg}")

    return a, b, c, d, px, py


def _raw_crop_box(page: pikepdf.Page) -> tuple[float, float, float, float]:
    box = page.get("/CropBox", page.get("/MediaBox", None))
    if box is None:
        return 0.0, 0.0, 612.0, 792.0
    vals = [float(v) for v in box]
    return vals[0], vals[1], vals[2], vals[3]


def _wrap_page_graphics_state(pdf: pikepdf.Pdf, page: pikepdf.Page, extra_stream: bytes) -> None:
    """Isolate existing content streams inside q..Q before appending extra_stream."""
    q_open = pdf.make_stream(b"q\n")
    q_close = pdf.make_stream(b"\nQ\n")
    txt_stream = pdf.make_stream(extra_stream)
    existing = page.get("/Contents", None)
    if isinstance(existing, pikepdf.Array):
        page["/Contents"] = pikepdf.Array([q_open, *list(existing), q_close, txt_stream])
    elif existing is not None:
        page["/Contents"] = pikepdf.Array([q_open, existing, q_close, txt_stream])
    else:
        page["/Contents"] = txt_stream


class SurgicalPdfEmitter:
    """Emits aligned invisible Unicode text layers over existing PDFs without touching images."""

    @staticmethod
    def _words_to_inject(
        page_doc: PageDocument, line_words: tuple[WordNode, ...]
    ) -> list[WordNode]:
        active = [w for w in line_words if w.suppressed_reason is None]
        if page_doc.classification == PageClass.HYBRID_GAPS:
            return [w for w in active if w.provenance != TextProvenance.NATIVE_VECTOR]
        return active

    def _build_page_text_stream(
        self,
        page_doc: PageDocument,
        page: pikepdf.Page,
        font_builder: SharedGlyphlessFontBuilder,
    ) -> tuple[bytes | None, int]:
        cx0, cy0, cx1, cy1 = _raw_crop_box(page)
        rot = int(page.get("/Rotate", 0)) % 360
        raw_w = max(1.0, cx1 - cx0)
        raw_h = max(1.0, cy1 - cy0)
        vis_w, vis_h = (raw_h, raw_w) if rot in (90, 270) else (raw_w, raw_h)

        sx = vis_w / page_doc.width_pt
        sy = vis_h / page_doc.height_pt

        ops: list[str] = ["q", "BT", "3 Tr"]
        words_injected = 0
        ordered_regions = sorted(page_doc.regions, key=lambda r: r.reading_order)

        for region in ordered_regions:
            for line in region.lines:
                tokens = self._words_to_inject(page_doc, line.words)
                if not tokens:
                    continue

                line_h = max(3.0, line.bbox.height * sy)
                fontsize = max(3.5, line_h * 0.85)
                ops.append(f"{GLYPHLESS_FONT_RESOURCE_NAME} {fontsize:.2f} Tf")

                for idx, tok in enumerate(tokens):
                    is_last = idx == len(tokens) - 1
                    word_txt = tok.text.strip()
                    if not word_txt:
                        continue

                    if is_last:
                        emit_txt = word_txt
                        target_w = max(1.0, tok.bbox.width * sx)
                    else:
                        emit_txt = word_txt + " "
                        gap_w = max(tok.bbox.width, tokens[idx + 1].bbox.x0 - tok.bbox.x0)
                        target_w = max(1.0, gap_w * sx)

                    vx = tok.bbox.x0 * sx
                    tok_h = max(3.0, tok.bbox.height * sy)
                    vy_base = (tok.bbox.y1 * sy) - (tok_h * 0.15)
                    a, b, c, d, px, py = vis_to_raw_tm(
                        vx=vx,
                        vy_base=vy_base,
                        angle_deg=tok.angle_deg,
                        rotation_deg=rot,
                        cx0=cx0,
                        cy0=cy0,
                        cx1=cx1,
                        cy1=cy1,
                    )

                    advance_factor = GLYPHLESS_DEFAULT_WIDTH / 1000.0
                    natural_w = max(0.25, len(emit_txt) * advance_factor * fontsize)
                    tz = max(5.0, min(800.0, 100.0 * target_w / natural_w))
                    hex_cids = font_builder.register_text(emit_txt)

                    ops.append(
                        f"{tz:.2f} Tz {a:.5f} {b:.5f} {c:.5f} {d:.5f} {px:.2f} {py:.2f} Tm "
                        f"<{hex_cids}> Tj"
                    )
                    words_injected += 1

        if words_injected == 0:
            return None, 0

        ops.extend(["ET", "Q"])
        return ("\n".join(ops) + "\n").encode("ascii"), words_injected

    def emit_sync(
        self,
        src_pdf: Path,
        dst_pdf: Path,
        document: DocumentIR,
    ) -> EmissionReport:
        """Synchronously strip broken layers and inject DocumentIR text into dst_pdf."""
        dst_pdf.parent.mkdir(parents=True, exist_ok=True)
        font_builder = SharedGlyphlessFontBuilder()
        pages_by_num = {p.page_number: p for p in document.pages}

        pages_processed = 0
        pages_stripped = 0
        total_words_injected = 0
        attached_page_indices: list[int] = []
        before_image_hashes: dict[int, dict[str, str]] = {}

        with pikepdf.open(src_pdf) as pdf:
            for idx, page in enumerate(pdf.pages):
                page_num = idx + 1
                before_image_hashes[idx] = collect_image_hashes(page.get("/Resources", None))
                page_doc = pages_by_num.get(page_num)
                if page_doc is None:
                    continue

                pages_processed += 1
                if (
                    page_doc.classification in {PageClass.VECTOR_CLEAN, PageClass.OCR_HEALTHY}
                    and page_doc.strip_mode == StripMode.NONE
                ):
                    continue

                if page_doc.strip_mode != StripMode.NONE:
                    if page_doc.strip_mode == StripMode.ALL_TEXT and not before_image_hashes[idx]:
                        raise PdfStripError(
                            f"Refusing StripMode.ALL_TEXT on page {page_num}: "
                            "page has no image XObjects."
                        )
                    strip_page_text(pdf, page, page_doc.strip_mode)
                    pages_stripped += 1

                stream_bytes, injected = self._build_page_text_stream(page_doc, page, font_builder)
                if stream_bytes is not None:
                    _wrap_page_graphics_state(pdf, page, stream_bytes)
                    attached_page_indices.append(idx)
                    total_words_injected += injected

            shared_fonts_count = 0
            if attached_page_indices:
                shared_font_obj = font_builder.build_pdf_font_object(pdf)
                shared_fonts_count = 1
                for idx in attached_page_indices:
                    SharedGlyphlessFontBuilder.attach_font_to_page(
                        pdf,
                        pdf.pages[idx],
                        shared_font_obj,
                        GLYPHLESS_FONT_RESOURCE_NAME,
                    )

            for idx, expected_hashes in before_image_hashes.items():
                after_hashes = collect_image_hashes(pdf.pages[idx].get("/Resources", None))
                if expected_hashes != after_hashes:
                    raise PdfStripError(
                        f"Page {idx + 1} image XObjects changed unexpectedly during emission."
                    )

            pdf.save(
                str(dst_pdf),
                compress_streams=True,
                object_stream_mode=pikepdf.ObjectStreamMode.generate,
            )

        size_kb = round(dst_pdf.stat().st_size / 1024.0, 2)
        return EmissionReport(
            output_path=str(dst_pdf.resolve()),
            pages_processed=pages_processed,
            pages_stripped=pages_stripped,
            words_injected=total_words_injected,
            unique_glyphs=font_builder.unique_glyph_count,
            shared_type0_fonts=shared_fonts_count,
            images_lossless=True,
            output_size_kb=size_kb,
        )

    async def emit(
        self,
        src_pdf: Path,
        dst_pdf: Path,
        document: DocumentIR,
    ) -> EmissionReport:
        """Asynchronously emit a surgical PDF without blocking the event loop."""
        return await asyncio.to_thread(self.emit_sync, src_pdf, dst_pdf, document)
