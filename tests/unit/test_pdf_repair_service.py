"""Offline unit tests for surgical PdfRepairService across all 5 PageClass workflows."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pikepdf
import pymupdf
import pytest
from numpy.typing import NDArray
from PIL import Image

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    PageClass,
    RegionKind,
    StripMode,
    TextProvenance,
    WordNode,
    load_document_ir,
)
from flip2pdf.repositories.pdf.surgical_emitter import SurgicalPdfEmitter
from flip2pdf.services.cascade_ocr import CascadeOcrService
from flip2pdf.services.pdf_repair_service import PdfRepairService


class _FakeDetector:
    """Returns two boxes on HYBRID_GAPS page 4, one covering native text and one gap."""

    async def detect(self, image_rgb: NDArray[np.uint8]) -> tuple[BBox, ...]:
        h, w = image_rgb.shape[:2]
        return (
            BBox(
                x0=40.0 * w / 612.0, y0=60.0 * h / 792.0, x1=240.0 * w / 612.0, y1=90.0 * h / 792.0
            ),
            BBox(
                x0=40.0 * w / 612.0,
                y0=200.0 * h / 792.0,
                x1=220.0 * w / 612.0,
                y1=230.0 * h / 792.0,
            ),
        )


class _FakeLayout:
    async def analyze(self, image_rgb: NDArray[np.uint8]) -> tuple[LayoutRegion, ...]:
        h, w = image_rgb.shape[:2]
        return (
            LayoutRegion(
                region_id="b0",
                kind=RegionKind.BODY,
                reading_order=0,
                bbox=BBox(x0=0, y0=0, x1=float(w), y1=float(h)),
            ),
        )


class _FakeRecognizer:
    async def recognize(
        self, image_rgb: NDArray[np.uint8], language: str = "en"
    ) -> tuple[LineNode, ...]:
        h, w = image_rgb.shape[:2]
        return (
            LineNode(
                bbox=BBox(
                    x0=40.0 * w / 612.0,
                    y0=60.0 * h / 792.0,
                    x1=220.0 * w / 612.0,
                    y1=85.0 * h / 792.0,
                ),
                words=(
                    WordNode(
                        text="Repaired",
                        bbox=BBox(
                            x0=40.0 * w / 612.0,
                            y0=60.0 * h / 792.0,
                            x1=130.0 * w / 612.0,
                            y1=85.0 * h / 792.0,
                        ),
                        confidence=0.98,
                        provenance=TextProvenance.OCR_PASS1,
                    ),
                    WordNode(
                        text="CleanText",
                        bbox=BBox(
                            x0=140.0 * w / 612.0,
                            y0=60.0 * h / 792.0,
                            x1=235.0 * w / 612.0,
                            y1=85.0 * h / 792.0,
                        ),
                        confidence=0.97,
                        provenance=TextProvenance.OCR_PASS1,
                    ),
                ),
            ),
        )

    async def recognize_crop(
        self,
        crop_rgb: NDArray[np.uint8],
        crop_meta: object,
        language: str = "en",
    ) -> tuple[WordNode, ...]:
        from flip2pdf.repositories.ocr.crop_preprocessor import PreprocessedCrop

        assert isinstance(crop_meta, PreprocessedCrop)
        return (
            WordNode(
                text="GapRescued",
                bbox=crop_meta.map_to_page(2.0, 2.0, crop_meta.width - 2.0, crop_meta.height - 2.0),
                confidence=0.95,
                provenance=TextProvenance.OCR_RESCUE,
            ),
        )


class _PerfectVectorDetector:
    """Only returns the top box at (40,60..240,90) so vector/healthy pages get 100% recall."""

    def __init__(self, hybrid_page: bool = False) -> None:
        self._hybrid = hybrid_page

    async def detect(self, image_rgb: NDArray[np.uint8]) -> tuple[BBox, ...]:
        h, w = image_rgb.shape[:2]
        top = BBox(
            x0=40.0 * w / 612.0,
            y0=60.0 * h / 792.0,
            x1=240.0 * w / 612.0,
            y1=90.0 * h / 792.0,
        )
        if not self._hybrid:
            return (top,)
        gap = BBox(
            x0=40.0 * w / 612.0,
            y0=200.0 * h / 792.0,
            x1=220.0 * w / 612.0,
            y1=230.0 * h / 792.0,
        )
        return (top, gap)


def _create_five_class_pdf(path: Path) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (200, 260), "white").save(buf, format="PNG")
    img_raw = buf.getvalue()

    with pikepdf.Pdf.new() as pk:
        font = pk.make_indirect(
            pikepdf.Dictionary(
                {
                    "/Type": pikepdf.Name("/Font"),
                    "/Subtype": pikepdf.Name("/Type1"),
                    "/BaseFont": pikepdf.Name("/Helvetica"),
                    "/Encoding": pikepdf.Name("/WinAnsiEncoding"),
                }
            )
        )
        # Page 1: VECTOR_CLEAN (0 Tr, clean words covering box (40,60..240,90))
        p1 = pk.add_blank_page(page_size=(612, 792))
        p1["/Resources"] = pikepdf.Dictionary({"/Font": pikepdf.Dictionary({"/F1": font})})
        p1["/Contents"] = pk.make_stream(
            b"BT 0 Tr /F1 18 Tf 1 0 0 1 40 715 Tm (Official Vector Book) Tj ET"
        )

        # Page 2: OCR_HEALTHY (3 Tr, clean words covering box)
        p2 = pk.add_blank_page(page_size=(612, 792))
        p2["/Resources"] = pikepdf.Dictionary({"/Font": pikepdf.Dictionary({"/F1": font})})
        p2["/Contents"] = pk.make_stream(
            b"BT 3 Tr /F1 18 Tf 1 0 0 1 40 715 Tm (Healthy Hidden Layer) Tj ET"
        )

        # Page 3: OCR_BROKEN (0 Tr corrupted CMap-like brackets) + image XObject
        p3 = pk.add_blank_page(page_size=(612, 792))
        im3 = pk.make_stream(img_raw)
        im3["/Type"] = pikepdf.Name("/XObject")
        im3["/Subtype"] = pikepdf.Name("/Image")
        im3["/Width"] = 200
        im3["/Height"] = 260
        im3["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
        im3["/BitsPerComponent"] = 8
        p3["/Resources"] = pikepdf.Dictionary(
            {
                "/Font": pikepdf.Dictionary({"/F1": font}),
                "/XObject": pikepdf.Dictionary({"/Im3": im3}),
            }
        )
        p3["/Contents"] = pk.make_stream(
            b"q 612 0 0 792 0 0 cm /Im3 Do Q\n"
            b"BT 0 Tr /F1 16 Tf 1 0 0 1 40 715 Tm (9l d]n]d$ [`YjY[l]j) Tj ET"
        )

        # Page 4: IMAGE_ONLY (0 words) + image XObject
        p4 = pk.add_blank_page(page_size=(612, 792))
        im4 = pk.make_stream(img_raw + b"\x00")
        im4["/Type"] = pikepdf.Name("/XObject")
        im4["/Subtype"] = pikepdf.Name("/Image")
        im4["/Width"] = 200
        im4["/Height"] = 260
        im4["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
        im4["/BitsPerComponent"] = 8
        p4["/Resources"] = pikepdf.Dictionary({"/XObject": pikepdf.Dictionary({"/Im4": im4})})
        p4["/Contents"] = pk.make_stream(b"q 612 0 0 792 0 0 cm /Im4 Do Q")

        pk.save(str(path))


@pytest.mark.asyncio
async def test_pdf_repair_service_handles_vector_healthy_broken_and_image_only(
    tmp_path: Path,
) -> None:
    src = tmp_path / "four_classes.pdf"
    dst = tmp_path / "four_classes_repaired.pdf"
    ir_out = tmp_path / "four_classes.ir.json"
    _create_five_class_pdf(src)

    detector = _PerfectVectorDetector(hybrid_page=False)
    rec = _FakeRecognizer()
    cascade = CascadeOcrService(
        detector=detector,
        layout_analyzer=_FakeLayout(),
        primary_recognizer=rec,
        rescue_recognizer=rec,
    )
    service = PdfRepairService(
        cascade_ocr=cascade,
        detector=detector,
        emitter=SurgicalPdfEmitter(),
    )

    rep = await service.repair_pdf(src, dst, save_ir_path=ir_out)
    assert rep.total_pages == 4
    assert rep.pages[0].classification == PageClass.VECTOR_CLEAN
    assert rep.pages[1].classification == PageClass.OCR_HEALTHY
    assert rep.pages[2].classification == PageClass.OCR_BROKEN
    assert rep.pages[2].strip_mode == StripMode.ALL_TEXT
    assert rep.pages[3].classification == PageClass.IMAGE_ONLY
    assert rep.pages_passed_through == 2
    assert rep.pages_repaired == 2
    assert rep.images_lossless is True
    assert rep.question_marks_after == 0
    loaded_ir = load_document_ir(ir_out)
    assert len(loaded_ir.pages) == 4
    p0_text = " ".join(ln.text for reg in loaded_ir.pages[0].regions for ln in reg.lines)
    p1_text = " ".join(ln.text for reg in loaded_ir.pages[1].regions for ln in reg.lines)
    assert loaded_ir.pages[0].regions and "Official Vector Book" in p0_text
    assert loaded_ir.pages[1].regions and "Healthy Hidden Layer" in p1_text

    chk = pymupdf.open(dst)
    assert chk[0].get_text("text").strip() == "Official Vector Book"
    assert chk[1].get_text("text").strip() == "Healthy Hidden Layer"
    assert "d]n]d$" not in chk[2].get_text("text")
    assert [w[4] for w in chk[2].get_text("words")] == ["Repaired", "CleanText"]
    assert [w[4] for w in chk[3].get_text("words")] == ["Repaired", "CleanText"]
    chk.close()


@pytest.mark.asyncio
async def test_pdf_repair_service_hybrid_gaps_injects_only_new_words(tmp_path: Path) -> None:
    src = tmp_path / "hybrid.pdf"
    dst = tmp_path / "hybrid_repaired.pdf"
    with pikepdf.Pdf.new() as pk:
        font = pk.make_indirect(
            pikepdf.Dictionary(
                {
                    "/Type": pikepdf.Name("/Font"),
                    "/Subtype": pikepdf.Name("/Type1"),
                    "/BaseFont": pikepdf.Name("/Helvetica"),
                    "/Encoding": pikepdf.Name("/WinAnsiEncoding"),
                }
            )
        )
        pg = pk.add_blank_page(page_size=(612, 792))
        pg["/Resources"] = pikepdf.Dictionary({"/Font": pikepdf.Dictionary({"/F1": font})})
        # Native visible text at top (matches top DBNet box; bottom box at y=200..230 is empty gap)
        pg["/Contents"] = pk.make_stream(
            b"BT 0 Tr /F1 18 Tf 1 0 0 1 40 715 Tm (Official Vector Header) Tj ET"
        )
        pk.save(str(src))

    detector = _PerfectVectorDetector(hybrid_page=True)
    rec = _FakeRecognizer()
    cascade = CascadeOcrService(
        detector=detector,
        layout_analyzer=_FakeLayout(),
        primary_recognizer=rec,
        rescue_recognizer=rec,
    )
    service = PdfRepairService(
        cascade_ocr=cascade,
        detector=detector,
        emitter=SurgicalPdfEmitter(),
    )
    rep = await service.repair_pdf(src, dst)
    assert rep.pages[0].classification == PageClass.HYBRID_GAPS
    assert rep.pages[0].strip_mode == StripMode.NONE

    chk = pymupdf.open(dst)
    words = [w[4] for w in chk[0].get_text("words")]
    chk.close()
    # Original 3 native words preserved ONCE (no duplicates) + 1 rescued gap word
    assert words.count("Official") == 1
    assert words.count("Vector") == 1
    assert words.count("Header") == 1
    assert "GapRescued" in words
    assert "Repaired" not in words


@pytest.mark.asyncio
async def test_pdf_repair_service_preserves_pure_vector_page_with_broken_cmap(
    tmp_path: Path,
) -> None:
    """Pure vector PDF (0 images, bad 0 Tr CMap) preserves vector glyphs and builds clean IR."""
    src = tmp_path / "vector_bad_cmap.pdf"
    dst = tmp_path / "vector_bad_cmap_repaired.pdf"
    ir_out = tmp_path / "vector_bad_cmap.ir.json"

    with pikepdf.Pdf.new() as pk:
        font = pk.make_indirect(
            pikepdf.Dictionary(
                {
                    "/Type": pikepdf.Name("/Font"),
                    "/Subtype": pikepdf.Name("/Type1"),
                    "/BaseFont": pikepdf.Name("/Helvetica"),
                    "/Encoding": pikepdf.Name("/WinAnsiEncoding"),
                }
            )
        )
        pg = pk.add_blank_page(page_size=(612, 792))
        pg["/Resources"] = pikepdf.Dictionary({"/Font": pikepdf.Dictionary({"/F1": font})})
        pg["/Contents"] = pk.make_stream(
            b'BT 0 Tr /F1 24 Tf 1 0 0 1 40 700 Tm (voce" meca"nicas 9l d]n]d$) Tj ET'
        )
        pk.save(str(src))

    detector = _PerfectVectorDetector(hybrid_page=False)
    rec = _FakeRecognizer()
    cascade = CascadeOcrService(
        detector=detector,
        layout_analyzer=_FakeLayout(),
        primary_recognizer=rec,
        rescue_recognizer=rec,
    )
    service = PdfRepairService(
        cascade_ocr=cascade,
        detector=detector,
        emitter=SurgicalPdfEmitter(),
    )

    rep = await service.repair_pdf(src, dst, save_ir_path=ir_out)
    assert rep.pages[0].classification == PageClass.VECTOR_CLEAN
    assert rep.pages[0].strip_mode == StripMode.NONE
    assert rep.pages_passed_through == 1
    assert rep.pages_repaired == 0

    # Visual PDF dark pixels (rendered glyphs) MUST match source exactly (no blanking!)
    d_src, d_dst = pymupdf.open(src), pymupdf.open(dst)
    try:
        arr1 = np.frombuffer(d_src[0].get_pixmap(dpi=100, alpha=False).samples, dtype=np.uint8)
        arr2 = np.frombuffer(d_dst[0].get_pixmap(dpi=100, alpha=False).samples, dtype=np.uint8)
        assert float((arr1 < 245).mean()) > 0.0
        assert abs(float((arr1 < 245).mean()) - float((arr2 < 245).mean())) < 1e-4
    finally:
        d_src.close()
        d_dst.close()

    # DocumentIR still receives clean Unicode OCR words for JSON/Markdown/HTML exports
    loaded_ir = load_document_ir(ir_out)
    ir_text = " ".join(ln.text for reg in loaded_ir.pages[0].regions for ln in reg.lines)
    assert "Repaired" in ir_text
