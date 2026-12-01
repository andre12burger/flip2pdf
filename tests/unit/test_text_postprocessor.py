"""Offline unit tests for TextPostprocessor (insert interpolation, glossary, PT/EN isolation)."""

from __future__ import annotations

from pathlib import Path

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    PageClass,
    PageDocument,
    RegionKind,
    TextProvenance,
    WordNode,
)
from flip2pdf.services.text_postprocessor import (
    align_region_with_reference,
    load_glossary,
    postprocess_spelling,
)


def _w(text: str, x0: float, x1: float, y0: float = 100.0, y1: float = 118.0) -> WordNode:
    return WordNode(
        text=text,
        bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
        confidence=0.95,
        provenance=TextProvenance.OCR_PASS1,
    )


def test_align_region_interpolates_inserted_word_between_anchors() -> None:
    """tag=='insert' in reference alignment must interpolate BBox between neighboring anchors."""
    region = LayoutRegion(
        region_id="r0",
        kind=RegionKind.BODY,
        reading_order=0,
        bbox=BBox(x0=40, y0=90, x1=350, y1=130),
        lines=(
            LineNode(
                bbox=BBox(x0=40, y0=100, x1=280, y1=118),
                words=(
                    _w("Cult", 40, 80),
                    # Missed word "the" belongs between x=80 and x=160
                    _w("Dragons", 160, 240),
                ),
            ),
        ),
    )

    updated, changes = align_region_with_reference(region, "Cult of the Dragons")
    assert changes == 2
    words = updated.lines[0].words
    assert [w.text for w in words] == ["Cult", "of", "the", "Dragons"]
    assert words[1].provenance == TextProvenance.REFERENCE_ALIGNED
    assert words[2].provenance == TextProvenance.REFERENCE_ALIGNED
    assert (
        80.0 <= words[1].bbox.x0 < words[1].bbox.x1 <= words[2].bbox.x0 < words[2].bbox.x1 <= 160.0
    )


def test_postprocess_spelling_protects_glossary_and_isolates_languages(tmp_path: Path) -> None:
    glossary_file = tmp_path / "glossary.txt"
    glossary_file.write_text("# RPG terms\nthc_custom\nfaerun\nwaterdeep\n", encoding="utf-8")
    glossary = load_glossary(glossary_file)

    en_page = PageDocument(
        page_number=1,
        width_pt=600.0,
        height_pt=800.0,
        classification=PageClass.IMAGE_ONLY,
        regions=(
            LayoutRegion(
                region_id="en",
                kind=RegionKind.BODY,
                reading_order=0,
                bbox=BBox(x0=20, y0=20, x1=400, y1=60),
                lines=(
                    LineNode(
                        bbox=BBox(x0=20, y0=20, x1=380, y1=40),
                        words=(
                            _w("thc", 20, 50),  # -> "the"
                            _w("faerun", 60, 120),  # protected by glossary!
                            _w("frec", 130, 170),  # -> "free"
                        ),
                    ),
                ),
            ),
        ),
    )
    en_fixed, en_count = postprocess_spelling(en_page, language="en-US", glossary=glossary)
    assert en_count == 2
    assert [w.text for w in en_fixed.regions[0].lines[0].words] == ["the", "faerun", "free"]

    pt_page = PageDocument(
        page_number=1,
        width_pt=600.0,
        height_pt=800.0,
        classification=PageClass.IMAGE_ONLY,
        regions=(
            LayoutRegion(
                region_id="pt",
                kind=RegionKind.BODY,
                reading_order=0,
                bbox=BBox(x0=20, y0=20, x1=400, y1=60),
                lines=(
                    LineNode(
                        bbox=BBox(x0=20, y0=20, x1=380, y1=40),
                        words=(
                            _w("CAPITULO", 20, 100),  # -> "CAPÍTULO"
                            _w("ancora", 110, 170),  # -> "âncora"
                            _w("nao", 180, 210),  # -> "não"
                            _w("dragao", 220, 280),  # -> "dragão"
                        ),
                    ),
                ),
            ),
        ),
    )
    pt_fixed, pt_count = postprocess_spelling(pt_page, language="pt-BR", glossary=glossary)
    assert pt_count == 4
    assert [w.text for w in pt_fixed.regions[0].lines[0].words] == [
        "CAPÍTULO",
        "âncora",
        "não",
        "dragão",
    ]
