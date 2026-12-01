"""Offline unit tests for lossless PdfOptimizer (SHA-256 XObject dedup, linearize, TOC)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pikepdf
from PIL import Image, ImageDraw

from flip2pdf.domain.ir import (
    BBox,
    DocumentIR,
    LayoutRegion,
    LineNode,
    PageClass,
    PageDocument,
    RegionKind,
    TextProvenance,
    WordNode,
)
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions, PdfOptimizer


def _build_pdf_with_duplicate_images(
    path: Path, page_count: int = 5, with_toc: bool = False
) -> bytes:
    """Create a multi-page PDF storing page_count distinct XObject streams of identical pixels."""
    im = Image.new("RGB", (600, 800), (242, 232, 205))
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 40, 560, 760], outline=(140, 40, 40), width=6)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with pikepdf.Pdf.new() as pk:
        for _ in range(page_count):
            pg = pk.add_blank_page(page_size=(612, 792))
            img_stream = pk.make_stream(png_bytes)
            img_stream["/Type"] = pikepdf.Name("/XObject")
            img_stream["/Subtype"] = pikepdf.Name("/Image")
            img_stream["/Width"] = 600
            img_stream["/Height"] = 800
            img_stream["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
            img_stream["/BitsPerComponent"] = 8
            pg["/Resources"] = pikepdf.Dictionary(
                {"/XObject": pikepdf.Dictionary({"/ImBg": img_stream})}
            )
            pg["/Contents"] = pk.make_stream(b"q 612 0 0 792 0 0 cm /ImBg Do Q")
        if with_toc:
            with pk.open_outline() as outline:
                outline.root.append(pikepdf.OutlineItem("Existing Chapter", 0))
        pk.save(str(path))
    return png_bytes


def test_pdf_optimizer_deduplicates_images_linearizes_and_generates_toc(tmp_path: Path) -> None:
    src = tmp_path / "dup5.pdf"
    dst = tmp_path / "dup5_opt.pdf"
    _build_pdf_with_duplicate_images(src, page_count=5, with_toc=False)

    doc_ir = DocumentIR(
        source_id="dup5",
        pages=tuple(
            PageDocument(
                page_number=idx,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.IMAGE_ONLY,
                regions=(
                    LayoutRegion(
                        region_id="t0",
                        kind=RegionKind.TITLE,
                        reading_order=0,
                        bbox=BBox(x0=40, y0=40, x1=300, y1=80),
                        lines=(
                            LineNode(
                                bbox=BBox(x0=40, y0=40, x1=300, y1=80),
                                words=(
                                    WordNode(
                                        text=f"Chapter {idx}",
                                        bbox=BBox(x0=40, y0=40, x1=300, y1=80),
                                        confidence=0.99,
                                        provenance=TextProvenance.OCR_PASS1,
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
            for idx in (1, 3)
        ),
    )

    rep = PdfOptimizer().optimize_sync(
        src,
        dst,
        options=OptimizeOptions(deduplicate_images=True, linearize=True, generate_toc=True),
        document_ir=doc_ir,
    )

    assert rep.duplicate_images_deduped == 4
    assert rep.after_size_kb < rep.before_size_kb
    assert rep.linearized is True
    assert rep.toc_preserved is False
    assert rep.toc_entries_added == 2

    with pikepdf.open(src) as pk_src:
        expected_sha = hashlib.sha256(
            bytes(pk_src.pages[0]["/Resources"]["/XObject"]["/ImBg"].read_raw_bytes())
        ).hexdigest()

    with pikepdf.open(dst) as pk_dst:
        assert pk_dst.is_linearized is True
        objgens = {pk_dst.pages[i]["/Resources"]["/XObject"]["/ImBg"].objgen for i in range(5)}
        assert len(objgens) == 1
        got_sha = hashlib.sha256(
            bytes(pk_dst.pages[0]["/Resources"]["/XObject"]["/ImBg"].read_raw_bytes())
        ).hexdigest()
        assert got_sha == expected_sha
        with pk_dst.open_outline() as outline:
            assert [item.title for item in outline.root] == ["Chapter 1", "Chapter 3"]


def test_pdf_optimizer_preserves_existing_toc(tmp_path: Path) -> None:
    src = tmp_path / "with_toc.pdf"
    dst = tmp_path / "with_toc_opt.pdf"
    _build_pdf_with_duplicate_images(src, page_count=2, with_toc=True)

    doc_ir = DocumentIR(
        source_id="with_toc",
        pages=(
            PageDocument(
                page_number=1,
                width_pt=612.0,
                height_pt=792.0,
                classification=PageClass.IMAGE_ONLY,
                regions=(
                    LayoutRegion(
                        region_id="t0",
                        kind=RegionKind.TITLE,
                        reading_order=0,
                        bbox=BBox(x0=40, y0=40, x1=250, y1=70),
                        lines=(
                            LineNode(
                                bbox=BBox(x0=40, y0=40, x1=250, y1=70),
                                words=(
                                    WordNode(
                                        text="Generated Title",
                                        bbox=BBox(x0=40, y0=40, x1=250, y1=70),
                                        confidence=0.99,
                                        provenance=TextProvenance.OCR_PASS1,
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    rep = PdfOptimizer().optimize_sync(
        src,
        dst,
        options=OptimizeOptions(generate_toc=True),
        document_ir=doc_ir,
    )
    assert rep.toc_preserved is True
    assert rep.toc_entries_added == 0
    with pikepdf.open(dst) as pk_dst, pk_dst.open_outline() as outline:
        assert [item.title for item in outline.root] == ["Existing Chapter"]
