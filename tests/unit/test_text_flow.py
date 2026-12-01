"""Offline unit tests for paragraph reflow and EN/PT-BR de-hyphenation."""

from __future__ import annotations

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    RegionKind,
    TextProvenance,
    WordNode,
)
from flip2pdf.services.text_flow import reflow_region_paragraphs


def _line(text: str, y0: float, x0: float = 40.0, h: float = 14.0) -> LineNode:
    bb = BBox(x0=x0, y0=y0, x1=x0 + max(20.0, len(text) * 5.0), y1=y0 + h)
    return LineNode(
        bbox=bb,
        words=(WordNode(text=text, bbox=bb, confidence=0.99, provenance=TextProvenance.OCR_PASS1),),
    )


def test_dehyphenation_and_compound_preservation_pt_and_en() -> None:
    pt_region = LayoutRegion(
        region_id="b_pt",
        kind=RegionKind.BODY,
        reading_order=0,
        bbox=BBox(x0=40, y0=40, x1=400, y1=260),
        lines=(
            _line("O aventureiro ficou empo-", 40),
            _line("leirado e deu boas-", 58),
            _line("vindas ao grupo. Tornou-", 76),
            _line("se o guia.", 94),
            # Large vertical gap -> new paragraph + bullet separation
            _line("• Item um", 135),
            _line("• Item dois", 155),
        ),
    )
    pt_paras = reflow_region_paragraphs(pt_region, language="pt-BR", enable_reflow=True)
    assert pt_paras == (
        "O aventureiro ficou empoleirado e deu boas-vindas ao grupo. Tornou-se o guia.",
        "• Item um",
        "• Item dois",
    )

    en_region = LayoutRegion(
        region_id="b_en",
        kind=RegionKind.BODY,
        reading_order=0,
        bbox=BBox(x0=40, y0=40, x1=400, y1=200),
        lines=(
            _line("Every 1st-", 40),
            _line("level hero applies a mod-", 58),
            _line("ifier safely.", 76),
        ),
    )
    en_paras = reflow_region_paragraphs(en_region, language="en", enable_reflow=True)
    assert en_paras == ("Every 1st-level hero applies a modifier safely.",)
