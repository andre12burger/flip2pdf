"""Offline unit tests for geometric table reconstruction from WordNodes."""

from __future__ import annotations

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    RegionKind,
    TextProvenance,
    WordNode,
)
from flip2pdf.services.table_reconstructor import reconstruct_table_cells


def _w(text: str, x0: float, y0: float, x1: float, y1: float) -> WordNode:
    return WordNode(
        text=text,
        bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
        confidence=0.98,
        provenance=TextProvenance.OCR_PASS1,
    )


def test_reconstruct_table_with_y_jitter_and_empty_cells() -> None:
    """Reconstruct 3-column table even with slight Y jitter and missing middle cell."""
    # Row 1: Score | Modifier | Cost  (y ~ 40)
    # Row 2: 1     | -5       | 0     (slight y jitter: 68, 70, 69)
    # Row 3: 14-15 |          | +2    (empty middle cell!)
    words = (
        _w("Score", 40, 40, 80, 54),
        _w("Modifier", 160, 41, 225, 55),
        _w("Cost", 300, 39, 335, 53),
        _w("1", 45, 68, 55, 82),
        _w("-5", 170, 70, 190, 84),
        _w("0", 305, 69, 315, 83),
        _w("14-15", 42, 98, 82, 112),
        _w("+2", 302, 99, 322, 113),
    )
    region = LayoutRegion(
        region_id="tbl_0",
        kind=RegionKind.TABLE,
        reading_order=0,
        bbox=BBox(x0=30, y0=30, x1=360, y1=130),
        lines=(LineNode(bbox=BBox(x0=30, y0=30, x1=360, y1=130), words=words),),
    )

    grid = reconstruct_table_cells(region)
    assert grid == (
        ("Score", "Modifier", "Cost"),
        ("1", "-5", "0"),
        ("14-15", "", "+2"),
    )
