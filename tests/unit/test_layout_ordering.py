"""Unit tests for region-first + local XY-Cut layout ordering."""

from flip2pdf.domain.ir import BBox, LayoutRegion, LineNode, RegionKind, TextProvenance, WordNode
from flip2pdf.services.layout_ordering import order_regions_and_lines


def _mk_line(text: str, x0: float, y0: float, x1: float, y1: float) -> LineNode:
    bb = BBox(x0=x0, y0=y0, x1=x1, y1=y1)
    word = WordNode(text=text, bbox=bb, provenance=TextProvenance.OCR_PASS1, confidence=0.99)
    return LineNode(words=(word,), bbox=bb)


def test_order_regions_full_width_title_two_columns_sidebar_footer() -> None:
    """Keep title first, read 2 columns left-then-right, and isolate sidebar/footer."""
    regions = [
        LayoutRegion(
            region_id="foot",
            kind=RegionKind.FOOTER,
            reading_order=99,
            bbox=BBox(x0=40, y0=750, x1=570, y1=775),
            lines=(_mk_line("PAGE_FOOTER", 40, 750, 180, 775),),
        ),
        LayoutRegion(
            region_id="right_col",
            kind=RegionKind.BODY,
            reading_order=99,
            bbox=BBox(x0=320, y0=120, x1=570, y1=700),
            lines=(
                _mk_line("RIGHT_2", 320, 160, 560, 180),
                _mk_line("RIGHT_1", 320, 120, 560, 140),
            ),
        ),
        LayoutRegion(
            region_id="side",
            kind=RegionKind.SIDEBAR,
            reading_order=99,
            bbox=BBox(x0=180, y0=200, x1=420, y1=320),
            lines=(_mk_line("SIDEBAR_NOTE", 185, 210, 410, 230),),
        ),
        LayoutRegion(
            region_id="left_col",
            kind=RegionKind.BODY,
            reading_order=99,
            bbox=BBox(x0=40, y0=120, x1=280, y1=700),
            lines=(
                _mk_line("LEFT_2", 40, 160, 270, 180),
                _mk_line("LEFT_1", 40, 120, 270, 140),
            ),
        ),
        LayoutRegion(
            region_id="title",
            kind=RegionKind.TITLE,
            reading_order=99,
            bbox=BBox(x0=40, y0=40, x1=570, y1=90),
            lines=(_mk_line("CHAPTER_TITLE", 40, 40, 570, 90),),
        ),
    ]

    ordered = order_regions_and_lines(regions, page_width=612.0, page_height=792.0)
    assert [r.region_id for r in ordered] == ["title", "left_col", "right_col", "side", "foot"]
    assert [r.reading_order for r in ordered] == [0, 1, 2, 3, 4]
    flat_lines = [ln.text for r in ordered for ln in r.lines]
    assert flat_lines == [
        "CHAPTER_TITLE",
        "LEFT_1",
        "LEFT_2",
        "RIGHT_1",
        "RIGHT_2",
        "SIDEBAR_NOTE",
        "PAGE_FOOTER",
    ]
