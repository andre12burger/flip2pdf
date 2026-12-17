"""Unit & integration tests for surgical GlyphlessFont emitter, stripper, and DocumentIR."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pikepdf
import pymupdf
import pytest
from PIL import Image

from flip2pdf.domain.exceptions import PdfStripError
from flip2pdf.domain.ir import (
    BBox,
    DocumentIR,
    LayoutRegion,
    LineNode,
    PageClass,
    PageDocument,
    RegionKind,
    StripMode,
    SuppressionReason,
    TextProvenance,
    WordNode,
    load_document_ir,
    save_document_ir,
)
from flip2pdf.repositories.pdf.surgical_emitter import SurgicalPdfEmitter
from flip2pdf.repositories.pdf.text_stripper import collect_image_hashes, inspect_page_tr_modes

TORTURE_TOKENS = [
    "CAPÍTULO—1",
    "Dragão–Ação",
    "Informação",
    "½",
    "¼",
    "“Teste”",
    "♦",
    "€100",
]


def _make_word_line(
    words: list[tuple[str, float, float, float, float]],
    angle_deg: float = 0.0,
    prov: TextProvenance = TextProvenance.OCR_PASS1,
) -> LineNode:
    nodes = tuple(
        WordNode(
            text=txt,
            bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
            angle_deg=angle_deg,
            confidence=0.98 if prov != TextProvenance.NATIVE_VECTOR else None,
            provenance=prov,
        )
        for txt, x0, y0, x1, y1 in words
    )
    return LineNode(
        words=nodes,
        bbox=BBox(
            x0=min(w.bbox.x0 for w in nodes),
            y0=min(w.bbox.y0 for w in nodes),
            x1=max(w.bbox.x1 for w in nodes),
            y1=max(w.bbox.y1 for w in nodes),
        ),
        angle_deg=angle_deg,
    )


def _create_image_pdf_page(
    path: Path,
    page_count: int = 1,
    rotation: int = 0,
    crop_box: tuple[float, float, float, float] | None = None,
) -> None:
    doc = pymupdf.open()
    buf = io.BytesIO()
    Image.new("RGB", (200, 260), (245, 240, 225)).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    for _ in range(page_count):
        page = doc.new_page(width=612, height=792)
        page.insert_image(pymupdf.Rect(0, 0, 612, 792), stream=img_bytes)
        if crop_box is not None:
            page.set_cropbox(pymupdf.Rect(*crop_box))
        if rotation:
            page.set_rotation(rotation)
    doc.save(str(path), deflate=True)
    doc.close()


def test_document_ir_atomic_roundtrip(tmp_path: Path) -> None:
    ir = DocumentIR(
        source_id="test_book",
        title="Test Compendium",
        language="pt-BR",
        pages=(
            PageDocument(
                page_number=1,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.IMAGE_ONLY,
                regions=(
                    LayoutRegion(
                        region_id="r1",
                        kind=RegionKind.TITLE,
                        reading_order=0,
                        bbox=BBox(x0=40, y0=40, x1=300, y1=70),
                        lines=(_make_word_line([("CAPÍTULO—1", 40, 40, 180, 65)]),),
                    ),
                ),
            ),
        ),
    )
    ir_path = tmp_path / "doc.ir.json"
    save_document_ir(ir, ir_path)
    loaded = load_document_ir(ir_path)
    assert loaded == ir


def test_unicode_torture_and_all_rotations_with_shifted_cropbox(tmp_path: Path) -> None:
    """Verify 0 '?' chars and exact visual alignment across 0, 90, 180, 270 deg + CropBox."""
    emitter = SurgicalPdfEmitter()

    for rot in (0, 90, 180, 270):
        src_pdf = tmp_path / f"src_rot_{rot}.pdf"
        dst_pdf = tmp_path / f"dst_rot_{rot}.pdf"
        # Raw CropBox [20, 40, 592, 762] -> unrotated vis size 572 x 722
        doc_raw = pikepdf.Pdf.new()
        pg = doc_raw.add_blank_page(page_size=(612, 792))
        pg["/CropBox"] = pikepdf.Array([20, 40, 592, 762])
        pg["/Rotate"] = rot
        doc_raw.save(str(src_pdf))
        doc_raw.close()

        vis_w, vis_h = (722.0, 572.0) if rot in (90, 270) else (572.0, 722.0)
        word_entries = [
            (tok, 40.0, 80.0 + idx * 35.0, 160.0, 100.0 + idx * 35.0)
            for idx, tok in enumerate(TORTURE_TOKENS)
        ]
        lines = tuple(_make_word_line([entry]) for entry in word_entries)
        doc_ir = DocumentIR(
            source_id=f"rot_{rot}",
            pages=(
                PageDocument(
                    page_number=1,
                    width_pt=vis_w,
                    height_pt=vis_h,
                    rotation_deg=rot,
                    classification=PageClass.IMAGE_ONLY,
                    regions=(
                        LayoutRegion(
                            region_id="main",
                            kind=RegionKind.BODY,
                            reading_order=0,
                            bbox=BBox(x0=0, y0=0, x1=vis_w, y1=vis_h),
                            lines=lines,
                        ),
                    ),
                ),
            ),
        )

        report = emitter.emit_sync(src_pdf, dst_pdf, doc_ir)
        assert report.words_injected == len(TORTURE_TOKENS)
        assert report.shared_type0_fonts == 1

        chk = pymupdf.open(dst_pdf)
        cpage = chk[0]
        full_text = cpage.get_text("text")
        assert full_text.count("?") == 0
        for tok in TORTURE_TOKENS:
            assert tok in full_text

        extracted = cpage.get_text("words")
        assert len(extracted) == len(TORTURE_TOKENS)
        first_rect = pymupdf.Rect(extracted[0][:4]) * cpage.rotation_matrix
        assert abs(first_rect.x0 - 40.0) < 2.0
        assert abs(first_rect.y0 - 80.0) < 6.0
        chk.close()


def test_multipage_shared_glyphless_font_overhead_under_20kb(tmp_path: Path) -> None:
    """10-page document must share ONE Type0 font object and keep total font overhead < 20 KB."""
    src_pdf = tmp_path / "ten_pages_src.pdf"
    dst_pdf = tmp_path / "ten_pages_dst.pdf"
    base_pk_pdf = tmp_path / "ten_pages_pk_base.pdf"
    _create_image_pdf_page(src_pdf, page_count=10)

    # Normalize src_pdf with the same pikepdf compression flags for exact delta measurement
    with pikepdf.open(src_pdf) as pk:
        pk.save(
            str(base_pk_pdf),
            compress_streams=True,
            object_stream_mode=pikepdf.ObjectStreamMode.generate,
        )

    pages: list[PageDocument] = []
    for p_idx in range(1, 11):
        lines = tuple(
            _make_word_line(
                [
                    ("Dragão", 40, 60 + row * 24, 100, 78 + row * 24),
                    (f"Página{p_idx}", 110, 60 + row * 24, 180, 78 + row * 24),
                    ("Informação—Teste", 190, 60 + row * 24, 340, 78 + row * 24),
                ]
            )
            for row in range(10)
        )
        pages.append(
            PageDocument(
                page_number=p_idx,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.IMAGE_ONLY,
                regions=(
                    LayoutRegion(
                        region_id="body",
                        kind=RegionKind.BODY,
                        reading_order=0,
                        bbox=BBox(x0=30, y0=50, x1=400, y1=400),
                        lines=lines,
                    ),
                ),
            )
        )

    doc_ir = DocumentIR(source_id="ten_pages", pages=tuple(pages))
    report = SurgicalPdfEmitter().emit_sync(src_pdf, dst_pdf, doc_ir)

    assert report.pages_processed == 10
    assert report.shared_type0_fonts == 1
    assert report.words_injected == 300
    assert report.images_lossless is True

    # Confirm all 10 pages reference the exact same indirect Type0 font objgen
    with pikepdf.open(dst_pdf) as pk:
        font_objgens = {pk.pages[i]["/Resources"]["/Font"]["/FGLY"].objgen for i in range(10)}
        assert len(font_objgens) == 1

    base_kb = base_pk_pdf.stat().st_size / 1024.0
    final_kb = dst_pdf.stat().st_size / 1024.0
    overhead_kb = final_kb - base_kb
    assert overhead_kb < 20.0


def test_surgical_strip_invisible_only_and_all_text_lossless_xobjects(tmp_path: Path) -> None:
    """Verify INVISIBLE_ONLY and ALL_TEXT strip without duplicates or XObject alteration."""
    # Case 1: Page with visible 0 Tr + old invisible 3 Tr + direct image + Form-nested image
    src1 = tmp_path / "mixed_3tr.pdf"
    dst1 = tmp_path / "mixed_3tr_repaired.pdf"
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    img_raw = buf.getvalue()

    with pikepdf.Pdf.new() as pk:
        page = pk.add_blank_page(page_size=(612, 792))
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
        img_direct = pk.make_stream(img_raw)
        img_direct["/Type"] = pikepdf.Name("/XObject")
        img_direct["/Subtype"] = pikepdf.Name("/Image")
        img_direct["/Width"] = 64
        img_direct["/Height"] = 64
        img_direct["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
        img_direct["/BitsPerComponent"] = 8

        img_nested = pk.make_stream(img_raw + b"\x00")
        img_nested["/Type"] = pikepdf.Name("/XObject")
        img_nested["/Subtype"] = pikepdf.Name("/Image")
        img_nested["/Width"] = 64
        img_nested["/Height"] = 64
        img_nested["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
        img_nested["/BitsPerComponent"] = 8

        form_xobj = pk.make_stream(
            b"q 100 0 0 100 50 50 cm /ImNest Do Q BT 3 Tr /F1 10 Tf (OLD_FORM) Tj ET"
        )
        form_xobj["/Type"] = pikepdf.Name("/XObject")
        form_xobj["/Subtype"] = pikepdf.Name("/Form")
        form_xobj["/BBox"] = pikepdf.Array([0, 0, 200, 200])
        form_xobj["/Resources"] = pikepdf.Dictionary(
            {
                "/Font": pikepdf.Dictionary({"/F1": font}),
                "/XObject": pikepdf.Dictionary({"/ImNest": img_nested}),
            }
        )

        page["/Resources"] = pikepdf.Dictionary(
            {
                "/Font": pikepdf.Dictionary({"/F1": font}),
                "/XObject": pikepdf.Dictionary({"/ImDir": img_direct, "/Fm1": form_xobj}),
            }
        )
        page["/Contents"] = pk.make_stream(
            b"BT 0 Tr /F1 12 Tf 1 0 0 1 40 740 Tm (KEEP_VISIBLE) Tj ET\n"
            b"BT 3 Tr /F1 12 Tf 1 0 0 1 40 700 Tm (OLD_INVISIBLE) Tj ET\n"
        )
        pk.save(str(src1))

    with pikepdf.open(src1) as pk_before:
        before_hashes = collect_image_hashes(pk_before.pages[0]["/Resources"])
        assert len(before_hashes) == 2

    doc_ir1 = DocumentIR(
        source_id="strip_3tr",
        pages=(
            PageDocument(
                page_number=1,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.OCR_BROKEN,
                strip_mode=StripMode.INVISIBLE_ONLY,
                regions=(
                    LayoutRegion(
                        region_id="r",
                        kind=RegionKind.BODY,
                        reading_order=0,
                        bbox=BBox(x0=40, y0=80, x1=220, y1=100),
                        lines=(_make_word_line([("NEW_CLEAN", 40, 80, 180, 98)]),),
                    ),
                ),
            ),
        ),
    )
    rep1 = SurgicalPdfEmitter().emit_sync(src1, dst1, doc_ir1)
    assert rep1.pages_stripped == 1
    assert rep1.images_lossless is True

    chk1 = pymupdf.open(dst1)
    txt1 = chk1[0].get_text("text")
    assert "KEEP_VISIBLE" in txt1
    assert "NEW_CLEAN" in txt1
    assert "OLD_INVISIBLE" not in txt1
    assert "OLD_FORM" not in txt1
    chk1.close()

    with pikepdf.open(dst1) as pk_after:
        after_hashes = collect_image_hashes(pk_after.pages[0]["/Resources"])
        assert after_hashes == before_hashes

    # Case 2: Page with 0 Tr corrupted CMap text -> ALL_TEXT strip -> 0 duplicated words
    src2 = tmp_path / "broken_0tr.pdf"
    dst2 = tmp_path / "broken_0tr_repaired.pdf"
    with pikepdf.Pdf.new() as pk:
        page = pk.add_blank_page(page_size=(612, 792))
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
        img = pk.make_stream(img_raw)
        img["/Type"] = pikepdf.Name("/XObject")
        img["/Subtype"] = pikepdf.Name("/Image")
        img["/Width"] = 64
        img["/Height"] = 64
        img["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
        img["/BitsPerComponent"] = 8
        page["/Resources"] = pikepdf.Dictionary(
            {
                "/Font": pikepdf.Dictionary({"/F1": font}),
                "/XObject": pikepdf.Dictionary({"/Im0": img}),
            }
        )
        page["/Contents"] = pk.make_stream(
            b"BT 0 Tr /F1 12 Tf 1 0 0 1 40 700 Tm (CORRUPT_GLYPH) Tj ET"
        )
        pk.save(str(src2))

    with pikepdf.open(src2) as pk2_before:
        expected_sha = hashlib.sha256(
            bytes(pk2_before.pages[0]["/Resources"]["/XObject"]["/Im0"].read_raw_bytes())
        ).hexdigest()

    doc_ir2 = DocumentIR(
        source_id="strip_0tr",
        pages=(
            PageDocument(
                page_number=1,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.OCR_BROKEN,
                strip_mode=StripMode.ALL_TEXT,
                regions=(
                    LayoutRegion(
                        region_id="r",
                        kind=RegionKind.BODY,
                        reading_order=0,
                        bbox=BBox(x0=40, y0=80, x1=220, y1=100),
                        lines=(_make_word_line([("RESTORED_WORD", 40, 80, 180, 98)]),),
                    ),
                ),
            ),
        ),
    )
    SurgicalPdfEmitter().emit_sync(src2, dst2, doc_ir2)
    chk2 = pymupdf.open(dst2)
    words2 = chk2[0].get_text("words")
    assert [w[4] for w in words2] == ["RESTORED_WORD"]
    chk2.close()
    with pikepdf.open(dst2) as pk2:
        got_sha = hashlib.sha256(
            bytes(pk2.pages[0]["/Resources"]["/XObject"]["/Im0"].read_raw_bytes())
        ).hexdigest()
        assert got_sha == expected_sha


def test_surgical_emitter_refuses_strip_all_text_without_images(tmp_path: Path) -> None:
    """Defense-in-depth: ALL_TEXT must never erase visible glyphs on an image-less vector page."""
    src_vec = tmp_path / "pure_vec.pdf"
    dst_vec = tmp_path / "pure_vec_out.pdf"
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
        page = pk.add_blank_page(page_size=(612, 792))
        page["/Resources"] = pikepdf.Dictionary({"/Font": pikepdf.Dictionary({"/F1": font})})
        page["/Contents"] = pk.make_stream(
            b"BT 0 Tr /F1 18 Tf 1 0 0 1 40 700 Tm (Visible Vector) Tj ET"
        )
        pk.save(str(src_vec))

    bad_ir = DocumentIR(
        source_id="pure_vec",
        pages=(
            PageDocument(
                page_number=1,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.OCR_BROKEN,
                strip_mode=StripMode.ALL_TEXT,
                regions=(),
            ),
        ),
    )
    with pytest.raises(PdfStripError):
        SurgicalPdfEmitter().emit_sync(src_vec, dst_vec, bad_ir)


def test_surgical_emitter_skips_suppressed_words(tmp_path: Path) -> None:
    """Words with suppressed_reason (LEGACY_OCR_IN_FIGURE / MANUAL_REVIEW_HIDE) must not emit."""
    src_pdf = tmp_path / "suppressed_src.pdf"
    dst_pdf = tmp_path / "suppressed_dst.pdf"
    _create_image_pdf_page(src_pdf, page_count=1)

    line = LineNode(
        bbox=BBox(x0=40, y0=80, x1=320, y1=100),
        words=(
            WordNode(
                text="KEEP_ACTIVE",
                bbox=BBox(x0=40, y0=80, x1=120, y1=98),
                confidence=0.98,
                provenance=TextProvenance.OCR_PASS1,
            ),
            WordNode(
                text="GHOST_ARTWORK",
                bbox=BBox(x0=130, y0=80, x1=220, y1=98),
                confidence=0.91,
                provenance=TextProvenance.OCR_PASS1,
                suppressed_reason=SuppressionReason.LEGACY_OCR_IN_FIGURE,
            ),
            WordNode(
                text="MANUAL_HIDDEN",
                bbox=BBox(x0=230, y0=80, x1=320, y1=98),
                confidence=0.95,
                provenance=TextProvenance.OCR_RESCUE,
                suppressed_reason=SuppressionReason.MANUAL_REVIEW_HIDE,
            ),
        ),
    )
    doc_ir = DocumentIR(
        source_id="suppressed_test",
        source_sha256="abc123",
        pages=(
            PageDocument(
                page_number=1,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.IMAGE_ONLY,
                dbnet_boxes_pt=(BBox(x0=40, y0=80, x1=120, y1=98),),
                regions=(
                    LayoutRegion(
                        region_id="r0",
                        kind=RegionKind.BODY,
                        reading_order=0,
                        bbox=BBox(x0=40, y0=80, x1=320, y1=100),
                        lines=(line,),
                    ),
                ),
            ),
        ),
    )

    report = SurgicalPdfEmitter().emit_sync(src_pdf, dst_pdf, doc_ir)
    assert report.words_injected == 1

    chk = pymupdf.open(dst_pdf)
    try:
        txt = chk[0].get_text("text")
        assert "KEEP_ACTIVE" in txt
        assert "GHOST_ARTWORK" not in txt
        assert "MANUAL_HIDDEN" not in txt
    finally:
        chk.close()


def test_inspect_page_tr_modes_recurses_nested_form_xobjects_with_cycle_guard(
    tmp_path: Path,
) -> None:
    """inspect_page_tr_modes must detect 3 Tr inside nested Form XObjects without cycling."""
    pdf_path = tmp_path / "nested_form_tr3.pdf"
    with pikepdf.Pdf.new() as pk:
        page = pk.add_blank_page(page_size=(612, 792))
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
        inner_form = pk.make_indirect(pk.make_stream(b"BT 3 Tr /F1 10 Tf (NESTED_OCR) Tj ET"))
        inner_form["/Type"] = pikepdf.Name("/XObject")
        inner_form["/Subtype"] = pikepdf.Name("/Form")
        inner_form["/BBox"] = pikepdf.Array([0, 0, 200, 200])

        outer_form = pk.make_indirect(pk.make_stream(b"/FmInner Do"))
        outer_form["/Type"] = pikepdf.Name("/XObject")
        outer_form["/Subtype"] = pikepdf.Name("/Form")
        outer_form["/BBox"] = pikepdf.Array([0, 0, 200, 200])
        outer_form["/Resources"] = pikepdf.Dictionary(
            {
                "/Font": pikepdf.Dictionary({"/F1": font}),
                "/XObject": pikepdf.Dictionary({"/FmInner": inner_form}),
            }
        )
        # Deliberate cycle back to outer_form to test objgen cycle protection
        inner_form["/Resources"] = pikepdf.Dictionary(
            {
                "/Font": pikepdf.Dictionary({"/F1": font}),
                "/XObject": pikepdf.Dictionary({"/FmCycle": outer_form}),
            }
        )

        page["/Resources"] = pikepdf.Dictionary(
            {"/XObject": pikepdf.Dictionary({"/FmOuter": outer_form})}
        )
        page["/Contents"] = pk.make_stream(b"/FmOuter Do")
        pk.save(str(pdf_path))

    with pikepdf.open(pdf_path) as pk:
        counts = inspect_page_tr_modes(pk.pages[0])
    assert counts == {3: 1}


def test_document_ir_v2_retrocompat_without_sha_or_dbnet_boxes() -> None:
    """Legacy v2 IR JSON without source_sha256 or dbnet_boxes_pt must still validate."""
    legacy_json = (
        '{"schema_version": 2, "source_id": "legacy", "pages": ['
        '{"page_number": 1, "width_pt": 612.0, "height_pt": 792.0, '
        '"classification": "image_only"}]}'
    )
    loaded = DocumentIR.model_validate_json(legacy_json)
    assert loaded.source_sha256 is None
    assert loaded.pages[0].dbnet_boxes_pt == ()
